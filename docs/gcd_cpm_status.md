# GCD/CPM 并行化 — 进度与交接（Status / Handoff）

> 本文是对话记录的压缩版。新会话先读本文即可继续。
> 完整设计见 `docs/gcd_cpm_parallelization.md`。

## 1. 目标与现状

- 目标：让修改版 GROMACS 4.6.7 的 GCD/CPM 恒电势算法支持 `-ntmpi N`（thread-MPI / DD）多 rank，且数值与单 rank 一致。
- 现状：**多 rank 已可用**（单 rank 逐位不变；多 rank step-0 势能/电极电荷与单 rank 浮点级一致；多 rank 确定性可复现）。
- 只支持 `-npme 0`（分离 PME 节点会 fatal 报错）；`-pd` 也会 fatal。

## 2. 构建 / 运行

- 源码：`F:\WSL\GROMACS\gcd_cpm`（WSL 里 `/mnt/f/WSL/GROMACS/gcd_cpm`）。
- 构建：`cd build && make -j16`（配置 `GMX_THREAD_MPI=ON` + `GMX_OPENMP=ON`）。
- 二进制：`build/src/kernel/mdrun_d`（double precision）。
- 回归脚本：
  - `build/phase0/run_reg2.sh`（openelectrode2：单/多 rank 对比，单 rank 应与 `singleA.gro` 逐位一致）。
  - `build/phase0/ener.sh`（step-0 势能对比）。
  - `build/mxene/run_mx.sh <steps> <ntmpi>`（MXENE 非恒等体系）。
  - `build/phase0_cmp.py <a.gro> <b.gro>`（逐原子最大坐标差）。
- 计时：`GMX_CPM_TIMING=1` 时每 10 次电荷更新打印 `pot/matvec/force` 秒数。

## 3. Git 历史（远端 `origin/main` = 最新）

```
74cdd0c Fix the electrode-matrix loading at startup
d37baa5 Add optional CPM sub-step timing (GMX_CPM_TIMING)
8d88831 C2: distributed reciprocal/bulk potential (no full-grid gather)
669c4f9 Use the electrode-record -> atom-index map (UserElectrodeID)
b5f4742 Validate the GCD/CPM electrode-site assumption
1ce95ad Phase E follow-up: master-only startup prints, -pd guard, fresh bulk grid
957078f Phase E: master-only output and -npme guard for GCD/CPM
73fa7e4 Phase B/C/D: multi-rank (DD) support for GCD/CPM
5cff969 Phase A: per-rank thread-local GCD/CPM state for thread-MPI
54527e9 Initial: GROMACS 4.6.7 with GCD/CPM constant-potential method
```

- 仓库：https://github.com/dafan1/gromacs-gcd-cpm （private，`gh` 登录为 `dafan1`）。
- **约定**：改动时原代码注释保留、不删除；每阶段可编译可回退（见 `AGENTS.md`）。
- `AGENTS.md` 和 `build/` 不进仓库；`docs/` 进仓库。

## 4. 已实现（Phase A–E + C2 + 映射 + 加载）

| 项 | 内容 |
|---|---|
| A | GCD/CPM 所有 `static`/全局改为 `GMX_GCD_THREAD_LOCAL`（`__thread`），per-rank；`pme.h` extern 同步 |
| B | `PotReal`、3DC `ElectricField`、`mu_tot`、bulk 电势：本地求和 + `gmx_sum` 归约 |
| C2 | `getPhiKOfElectrodeDist`：各 rank 只算本地 pmegrid 核心的 stencil 贡献 + 归约；`getPhiOfBulkDD` 同理。**去掉了全网格汇聚**（`gcd_gather_full_grid`/`fullgrid`） |
| D | `force_callzDD`：只给本地 home 体相原子加电极-体相力 |
| E | 输出（`BulkOUT.dat`、每电极点电荷、启动打印）仅 master；`-npme>0`/`-pd` 明确报错 |
| 映射 | `gcd_build_atom_map`/`gcd_is_electrode_atom`/`gcd_record_of_atom`/`gcd_atom_of_record`：用 `itpgcd.bin` 的 `UserElectrodeID` 处理"电极记录序 ≠ 原子序"。所有混用处已改 |
| 加载 | 不加载 `MatrixA.bin`（仅 rerun 用）；`inv_MatrixA_cc.bin` 一次 `fread` + 内存重排（原来 6100 万次逐元素 `fread`） |

## 5. 关键坑（务必记住）

1. **thread-MPI 的 `gmx_pme_do` 的 `bFirst` 块里不能做集合通信**（`gmx_sumd`/`gmx_sumi`/`gmx_bcast` 都会在 `tMPI_Thread_getspecific` 崩）。bCalcQ/bCalcF 块里可以。
2. **电极记录序 ≠ 原子序**：`itpgcd.bin` 每条记录存 `UserElectrodeID[j]`=原子号。原代码隐含假设两者相等（测试体系 openelectrode2 恰好相等；MXENE 是循环移位 3920 的非恒等）。
3. **DD 下 `md->start = 0`**；本地数组 `[0,homenr)` 是 home 原子；全局号用 `cr->dd->gatindex[local]`。
4. **`make_bsplines` 只对 `charge!=0` 的原子算权重**；构建电极 spline 要用非零 dummy 电荷（`elecQ=0.1`）。
5. 轨迹差异（多 rank vs 单 rank）是**并行 FFT 浮点舍入的混沌放大**，不是 bug（step-0 势能/电荷一致即正确）。

## 6. 测试体系

- `data/test/openelectrode2`：小体系（6580 原子，1360 电极，3DC/PME/Verlet，1000 步），**恒等映射**。
- `data/MXENE/initial/1_2V`：大体系（10928 原子，7840 电极，ewald-geometry=3d），**非恒等映射**。用 `-nsteps N` 覆盖步数。

## 7. 实测数据（MXENE，100 步，单 rank，每步）

| 子步骤 | 每步 | 占比 |
|---|---|---|
| `force_callz` | 0.295s | 67% |
| `getPhiOfElectrode` (pot) | 0.088s | 20% |
| `getChargeOfElectrode` (matvec) | 0.054s | 12% |
| PME spread/FFT/solve | 0.008s | 2% |

- 启动（读矩阵）修复前 27.1s → 修复后 3.2s。
- MXENE 20 步：单 rank 12.8s，2 rank 5.1s。

## 8. 未做 / 待办

1. **矩阵求解（`getChargeOfElectrode`）未并行**：每个 rank 复制整份 `inv_MatrixA`（MXENE 245 MB）并做满 O(N²)。ROI 中等（每步 ~12%），要并行需切分矩阵。**暂缓**。
2. **`getPhiOfElectrodeRerun` 未并行**：但当前根本不被调用（预留）。
3. **性能/扩展性**：小体系 PME 主导、看不出加速；大体系（MXENE）多 rank 有效。
4. **非恒等映射**已按逻辑实现，MXENE 实测通过；但缺少"同一物理体系、不同记录序结果应相同"的严格对照测试。
5. `gcd_make_full_splines` 仍是临时交换 PME 内部字段的 hack（只调一次，无性能影响）。

## 9. 已修复：DD 下电极电荷未计入能量（2026-09-13 发现并修复）

### 现象
MXENE，同一初始构型，对照 `data/MXENE/initial/1_2V/run.log`（原始代码，`-ntmpi 1`）：

| 配置 | 第 0 步 Potential | 第 1000 步 Potential |
|---|---|---|
| 原始代码（单 rank） | -1.787e6 | **+1.041e6** |
| 当前代码 `-ntmpi 1` | -1.787e6 | **+1.040e6**（正确） |
| 当前代码 `-ntmpi 2/4/8` | -1.787e6 | **-1.786e6**（错误，停在中性 Q=0 值） |

- 用 `Extract_Electrode_Charges.py` 对照 20 步电极电荷：单 rank 与 2 rank 的净电荷差仅 0.2%
  （单：V=-1 → -0.020935、V=+1 → +0.020928；2 rank：-0.020980 / +0.020938）。
- **电荷求解正确，只有能量错误**：DD 下 `Coulomb (SR)` 少了约 **2.8e6 kJ/mol**。
- 缺失项基本是**电极–电极/自能**（电极冻结，T-electrode=0），对电解质受力无贡献，
  因此轨迹仍只差 0.006 nm（20 步）——这就是此前误判"势能一致"的原因（当时只比了 step-0 与坐标）。

### 根因（已定位）
不是"halo 没写"这么简单。DD 每次**重分区**都会调用 `atoms2md()`（`domdec.c`）
用拓扑里的静态电荷**重建 `md->chargeA`**，把电极原子重置为初始（中性）电荷；
而 Verlet 非键核在**每次 neighbor search 时**把 `md->chargeA` 拷进 nbnxn buffer
（`nbnxn_atomdata_set`，`sim_util.c`）。两者叠加导致：每个 NS 步（每 `nstlist` 步）
buffer 里拿到的是被重置后的中性电极电荷 → 实空间 Coulomb 的电极自能整段消失。
单 rank 没有 DD 重分区，所以不受影响。

### 修复（已实现）
1. `force.c`：把 GCD 状态（`ElectrodeQ` 等）从 `do_force_lowlevel` 内部移到文件作用域，
   新增 `gcd_reapply_electrode_charges(cr, md)`，对**全部本地原子**（home + 通信 halo）
   用全局复制的 `ElectrodeQ` 写回 `md->chargeA`。
2. `sim_util.c`：在 `do_force_cutsVERLET()` 的 neighbor search **之前**调用
   `gcd_reapply_electrode_charges()`，保证 nbnxn buffer 拿到的是已求解的电极电荷。
3. `force.c` 内原来的 DD 写回循环从 `md->homenr` 扩到 `md->nr`（halo 也写），
   原 home-only 循环保留为注释。

### 验证（MXENE，1000 步，stdout 重定向到 `out_charge.txt` 与 log 分离）
| 配置 | 第 0 步 | 第 1000 步 Total | 每步平均 Total |
|---|---|---|---|
| 原始代码（单 rank，`run.log`） | -1.780e6 | +1.051e6 | — |
| 修复前 `-ntmpi 1` | -1.780e6 | +1.050e6 | 1.02055e6 |
| 修复前 `-ntmpi 4` | -1.780e6 | **-1.777e6（错）** | -1.77715e6 |
| **修复后 `-ntmpi 4`** | -1.780e6 | **+1.050e6** | **1.02055e6（与单 rank 一致）** |

- 单 rank 与 4 rank 的 step-1000 Total 均为 **+1.050e6**，每步平均均为 **1.02055e6**（逐位一致）。
- `Extract_Electrode_Charges.py`：净电极电荷 ±0.003～0.004 e（单/多 rank 同量级、异号配对正确）。
- 性能（1000 步）：单 rank 0.939 ns/day，4 rank **3.093 ns/day（3.3x）**。

### 回归验证（2026-09-13，P1）

| 体系 | 映射 | 单 rank | 4 rank | 性能（单/4） |
|---|---|---|---|---|
| openelectrode2 | 恒等 | 与参考 `singleA.gro` **逐位一致 0.000000 nm** | 3.16897e8（单 3.16896e8） | 1.617 / 3.483 ns/day |
| MXENE 1_2V | 非恒等 | 1.02055e6 | 1.02055e6 | 0.939 / 3.093 ns/day |
| MXENE 1_4V（±2.0 V） | 非恒等 | 1.02055e6 | 1.02056e6 | 0.952 / 3.048 ns/day |

- openelectrode2 单 rank 逐位等于参考 → 修复**未改变单 rank**；4 rank 能量一致。
- 1_4V 的 `UserSetPot` 是 ±2.0 V（1_2V 是 ±1.0 V），净感应电荷 ±0.054（约为 1_2V 的 16 倍）。
- 结论：修复对恒等/非恒等（不对称）映射体系都无破坏，单/多 rank 能量一致。

## 10. 可配置的 GCD/CPM 文件名（mdrun 命令行选项，2026-09-13 新增）

新增 5 个 mdrun 选项（默认值与原写死文件名一致，见 `src/mdlib/gcd_cpm.c` 里的
`gcd_control_file` / `gcd_matrix_file` / `gcd_matrix2_file` / `gcd_voltage_file` /
`gcd_charge_file`）：

| 选项 | 默认值 | 作用 |
|---|---|---|
| `-cpmcontrol` | `itpgcd.bin` | GCD/CPM 控制文件（电极位置/电位/映射） |
| `-cpmmatrix`  | `inv_MatrixA_cc.bin` | 电极逆矩阵（`getChargeOfElectrode`） |
| `-cpmmatrix2` | `MatrixA.bin` | 另一个矩阵，仅 rerun helper 用（正常不加载） |
| `-cpmvoltage` | `BulkOUT.dat` | 电压/电势输出文件 |
| `-cpmcharge`  | `out_charge.txt` | 电极电荷输出文件 |
| `-cpmrestart` | `gcd_cpm_restart.dat` | 断点续跑状态文件（波形相位/计数） |

示例：
```
mdrun_d -s run -deffnm run -ntmpi 4 -ntomp 1 \
        -cpmcontrol sys.itpgcd.bin -cpmmatrix sys.invM.bin \
        -cpmvoltage sys_volt.dat -cpmcharge sys_charge.txt
```

**行为变化（重要）**：
- 电极电荷原来用 `printf` 打到 **stdout**（所以要 `mdrun > out_charge.txt` 才能存下来）；
  现在默认直接写入 `out_charge.txt`（每次 `OutQfreq` 一行，仅 master rank）。
- 因此**不要再**把 stdout 重定向到 `out_charge.txt`（会与 mdrun 自己的写句柄冲突）；
  启动信息（`P=...`、GCD Parameters）仍走 stdout，可重定向到别的文件。
- 电荷文件：fresh run（step 0）以 `w` 截断；**续跑（step>0）以 `a` 追加**，保留重启前的历史。

实现位置：`gcd_cpm.c`（全局名 + 默认值）、`force.c`（控制文件/电荷文件）、
`pme.c`（控制文件/矩阵/电压文件/续跑状态）、`kernel/mdrun.c`（选项定义与解析）。

**电压文件列名**：`-cpmvoltage` 文件在为空时写入一次表头（以 `#` 开头，`np.loadtxt`
会自动跳过，`Memristor_Analysis.py` 不受影响），列依次为：

```
# bulk_pot  ave_pos_pot  ave_neg_pot  set_pos_pot  set_neg_pot
```

即：体相电位、正极平均电位、负极平均电位、正极设定电位、负极设定电位。
文件以 `a+` 打开，续跑追加时不会重复写表头。

## 11. 断点续跑（`-cpmrestart`，2026-09-13 新增）

**问题**：CPM 的电压波形相位 `index_potential`（`pme.c`）**不在 GROMACS 的 cpt 里**。
`-cpi` 续跑时它会从 0 重来 → 正弦/方波/三角等循环协议**从头重放**，续跑结果是错的。
GCD 将来的电流斜坡 `index_current` 同理。

**方案**：一个专用状态文件（默认 `gcd_cpm_restart.dat`，`-cpmrestart` 可改），与 `run.cpt` 独立。
文本格式一行：

```
GCDRESTART <version> <step> <index_potential> <ncount> <ncountCalPot> <externBulkPot> <externAvePosPot> <externAveNegPot> <PosUserSetOutputAve> <NegUserSetOutputAve>
```

- **写**：每个**电荷求解步**（`bCalcQ` 块开头，本步求解/累积之前，master rank）写一次。
  这样文件里的 `index_potential` 与累积量都代表"上一步求解结束时"的状态；
  因为 GROMACS 续跑会**重做 checkpoint 那一步**，存"步末"状态会把它重复计一次
  （相位/窗口各 +1），存"步初"状态才能与单次跑完全对齐。
- **读**：`gmx_pme_do` 的 `bFirst` 块，**仅当 `step>0`（续跑）**时读取；fresh run（step 0）
  忽略可能残留的旧文件。若 cpt 步数比文件新，`index_potential` 按
  `(current_step - file_step)/freqCal` 推进。
- **累积量也一并恢复**，所以 cpt 落在输出窗口**中间**时，续跑后的第一个输出窗口
  仍然是完整窗口（不会因为累积量被清零而均值偏小）。

**实测**：
- 相位精确：fresh 与"110 步 + 续跑 20 步"在 step 130 给出相同的
  `index_potential`(130)、`ncountCalPot`(10)、`set_pos_pot`(0.03911272865…)。
- 续跑 100→300 步：电荷文件 5→15 行（追加）、电压表头只 1 行、`set_pos_pot` 连续。
- fresh run 在旧目录里正确忽略残留的 restart 文件并截断电荷文件。
