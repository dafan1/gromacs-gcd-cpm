# GCD/CPM 并行化 — 进度与交接（Status / Handoff）

> 本文是对话记录的压缩版。新会话先读本文即可继续。
> 完整设计见 `docs/gcd_cpm_parallelization.md`。

## 1. 目标与现状

- 目标：让修改版 GROMACS 4.6.7 的 GCD/CPM 恒电势算法支持 `-ntmpi N`（thread-MPI / DD）多 rank，且数值与单 rank 一致。
- 现状：**多 rank 已可用且已与"初始代码"直接对照验证**（见 §12：同输入下 ntmpi4/ntmpi8 的电荷曲线与初始单 rank 相关 0.998+、能量差 0.15%）。
- **GCD（恒电流）功能已加回**（见 §14）：`CPMVoltageMode` 取负（−1..−9）= GCD，形状复用 CPM 的 1..9；需 N+2 逆矩阵。
- 只支持 `-npme 0`（分离 PME 节点会 fatal 报错）；`-pd` 也会 fatal。
- 已知：初始代码启动时**必须**有 `MatrixA.bin`（当前代码已跳过它）——见 §12 的坑。

## 2. 构建 / 运行

- 源码：`F:\WSL\GROMACS\gcd_cpm`（WSL 里 `/mnt/f/WSL/GROMACS/gcd_cpm`）。
- 构建：`cd build && make -j16`（配置 `GMX_THREAD_MPI=ON` + `GMX_OPENMP=ON`）。
- 二进制：`build/src/kernel/mdrun_d`（double precision）。
- 电极矩阵工具（`build/src/tools/`）：
  - `g_gcd_rawmatrix_d`：从 `.gro` 生成原始 A（`MatrixA.bin`）——见 §16。
  - `g_gcd_matrix_d`：从 A 生成 N+1/N+2 逆矩阵——见 §15。
  - `g_gcd_convert_d`：二进制↔文本——见 §16。
- python 辅助脚本：`cpm_scripts/`（见 §16）。
- 回归脚本：
  - `build/phase0/run_reg2.sh`（openelectrode2：单/多 rank 对比，单 rank 应与 `singleA.gro` 逐位一致）。
  - `build/phase0/ener.sh`（step-0 势能对比）。
  - `build/mxene/run_mx.sh <steps> <ntmpi>`（MXENE 非恒等体系）。
  - `build/phase0_cmp.py <a.gro> <b.gro>`（逐原子最大坐标差）。
- 计时：`GMX_CPM_TIMING=1` 时每 10 次电荷更新打印 `pot/matvec/force` 秒数。

## 3. Git 历史（远端 `origin/main` = 最新）

```
99f9b96 GCD output: write applied charge and current instead of set potential
adf2eb2 Memory-split the inverse-matrix load (per-rank rows)
4e0576c Parallelize getChargeOfElectrode (row-split matvec + reduction)
41fc1ac g_gcd_rawmatrix: OpenMP + itptools fast math and dx cache
10cbdef g_gcd_rawmatrix: use the project defaults and record validation
884195a Add g_gcd_rawmatrix tool (raw electrode matrix A)
3fbe1ac Add g_gcd_convert tool and cpm_scripts helper folder
c5da949 Add g_gcd_matrix tool to build the CPM/GCD electrode inverse matrix
c52ea41 docs: record GCD (constant-current) implementation and validation
7ebc1b1 Fix GCD charge sign: positive electrode carries +nowQset
e554df9 Add GCD (constant-current) mode on the shared CPM waveform
67aa439 gitignore: ignore exported conversation transcripts (docs/对话*.json)
f658624 docs: record initial-code validation (10V_350K_7) and session summary
a0cd618 CPM restart: write at step start so phase/window continue exactly
03468b0 Add CPM restart-state file and append charge output on continuation
8e57fcb docs: update parallelization plan and status with completed work
e8ac560 Ignore exported opencode session transcripts (docs/ses_*.json)
f0fd614 Add mdrun options for GCD/CPM file names; voltage column header
169e62c Fix DD energy: reapply electrode charges before the neighbour search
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

1. ~~**矩阵求解（`getChargeOfElectrode`）未并行**~~ **已解决**（见 §17）：按行切分 + `gmx_sumd` 归约
   （ntmpi8 从回退变成 7.25×），矩阵也按行**内存切分**（每 rank 245/nranks MB）。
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

## 12. 与"初始代码"的直接对比验证（2026-09-13，10V_350K_7）

### 场景与二进制
- 样板场景：`build/mxene/10V_350K_7`（10928 原子、7840 电极、非恒等映射 id 从 3920 起、
  `curve_mode=7`、10 V、350 K）。初始代码用里面的 `run_cpm_2.sh` 跑。
- **初始代码二进制**：`~/gromacs_cpm/bin/mdrun_d`（`grompp_d` 同目录），
  即 `run_cpm_2.sh` 用的 `$HOME/gromacs_cpm/bin/...`；只能单 rank。
- **新代码二进制**：`gcd_cpm/build/src/kernel/mdrun_d`。
- 两者用**同一套输入**（`itpgcd.bin`/`inv_MatrixA_cc.bin`/`start.gro`/`run.tpr`）。

### 关键坑：初始代码需要 `MatrixA.bin`
初始代码启动时会 `fopen("MatrixA.bin")` 并**在缺失时直接 `exit`**（`NOTE: MatrixA file
cannot be loaded, mission terminated.`）。当前代码已跳过它（只有 rerun 用）。
**跑初始代码时目录里必须有 `MatrixA.bin`（245 MB）**，否则会在打印 `P=...` 后立刻退出、
看不到任何电荷输出——这正是之前排查"初始二进制不输出电荷"的真凶。

### 结果 A：1000 步（5 ps，`OutQfreq=freqOut=1`）
| | V=−10 V 均值 | V=+10 V 均值 |
|---|---|---|
| 初始（`run_cpm_2.sh`，单 rank） | −3.7484 | +3.7484 |
| 新代码 ntmpi4 | −3.6251 | +3.6251 |

- 相关系数 `corr(init, new4) = 0.9975`；能量最大相对差 0.14%。
- 图：`build/mxene/compare_10v_charge.png`。

### 结果 B：10000 步（50 ps，`OutQfreq=freqOut=10`，轨迹每 1000 步）
同输入、同参数，三个运行：

| 运行 | 配置 | Wall | ns/day | 加速比 | corr(init) | 能量最大相对差 |
|---|---|---|---|---|---|---|
| init | ntmpi1 ntomp4 | **2466 s** | 1.752 | 1.00× | — | — |
| **new4** | ntmpi4 ntomp1 | **1331 s** | 3.245 | **1.85×** | 0.9993 | 1.49e-3 |
| new8 | ntmpi8 ntomp1 | 1524 s | 2.835 | 1.62× | 0.9985 | 1.61e-3 |

- 净电荷均值：init −10.6115 / new4 −10.5404 / new8 −10.4875（V=−10）。
- `corr(new4,new8)=0.9984`。
- 图：`build/mxene/compare_10k_charge.png`（三条曲线肉眼几乎重合）。
- 复现脚本：`build/mxene/run_10k.sh`（设置 A/B/C 并运行），结果在 `build/mxene/run10k/{init,new4,new8}/`。

### 结论
- **新代码 ntmpi4 与初始代码数值一致**（电荷相关 0.999，能量差 0.15%）。
- **ntmpi4 是这台机器（8 核 16 线程）上该体系的最佳并行度**（1.85×）；
  ntmpi8 因体系偏小（10928 原子拆 8 份）DD 开销超过收益，反而变慢。

### 关于旧生产数据的说明（避免再次踩坑）
`data/MXENE/initial/1_2V/` 的 `out_charge.txt`/`run.log` 是 **2026-08-25** 跑的，而其中的
`itpgcd.bin` 是 **2026-08-28** 重新生成的。所以**那份生产数据与当前输入不可直接比**——
曾因此误以为新代码净电荷差 70 倍；换成同一套输入（`10V_350K_7`）后就完全对上了。

### 环境里的 GROMACS 副本（排查时容易混）
- `~/gromacs_cpm/bin/`、`~/gromacs_ccm/bin/`：安装版（前者=初始 CPM 代码）。
- `/root/gcd_cpm/`、`/root/gcd_ccm/`：源码 + build。
- `gcd_cpm_backup/`（源码 force.c md5 `53017f8...` = `CPM/code/gcd_cpm`）。
- `CPM/code/gcd_cpm/`：源码 + build。
- 当前工作仓库：`gcd_cpm/`。
> 这些副本**没有被本次会话改动**（只新增了 `gcd_cpm_backup/build_init/` 临时构建目录）。

## 13. 本次会话小结（2026-09-13）

1. **修复 DD 能量 bug**（`169e62c`）：DD 重分区 `atoms2md` 重置 `chargeA`，导致电极自能
   从实空间 Coulomb 消失。新增 `gcd_reapply_electrode_charges()`，在 neighbor search 前
   把电极电荷写回全部本地原子（home+halo）。
2. **新增 5 个 mdrun 文件选项**（`f0fd614`）：`-cpmcontrol/-cpmmatrix/-cpmmatrix2/
   -cpmvoltage/-cpmcharge`；电荷改为写文件（默认 `out_charge.txt`）；电压文件加列名表头。
3. **新增断点续跑**（`03468b0`+`a0cd618`）：`-cpmrestart`（默认 `gcd_cpm_restart.dat`），
   记录波形相位/计数/累积量；写"步初"状态以对齐 GROMACS 的重做步；续跑时电荷文件追加。
4. **回归验证**：openelectrode2（恒等，单 rank 逐位等于参考）、MXENE 1_2V/1_4V。
5. **与初始代码直接对比**（§12）：10V_350K_7，1000/10000 步，ntmpi4 与初始单 rank
   电荷相关 0.999、能量差 0.15%；ntmpi4 1.85×。
6. 文档：`gcd_cpm_parallelization.md` 已更新完成状态；本文补 §9–§13。

**下一步候选**：① `getChargeOfElectrode` 的 matvec 并行化（每步 ~12%）；② 生产切
`-ntmpi 4` 并更新 `run_cpm.sh`（去掉 `> out_charge.txt` 重定向）；③ GCD 多形状实测
（正弦/方波/整流、带 `CycleStart/End` 的循环窗口）。

## 14. GCD（恒电流）功能 — 已实现（2026-09-13）

### 模式选择（`CPMVoltageMode`，itpgcd.bin offset 12）
- `>= 0`：CPM（恒压），0–9 原样不变。
- `-1 .. -9`：GCD（恒电流），波形形状取 `|mode|`，与 CPM 共用同一张表：
  1 方波(双极性)、2 三角(双极性)、3 正弦(双极性)、4 方波(正滤波)、5 三角(正滤波)、
  6 正弦(正滤波)、7 恒定、8 绝对值三角、9 绝对值正弦。
- 其它（含遗留的 1360）：走 CPM 默认"无限恒定"，保持向后兼容。
- **原版单峰三角**（`0→Q→0`）= 模式 8 + 周期 2×（模式 8 每周期两个正峰，各占半周期）。

### 实现
| 文件 | 内容 |
|---|---|
| `gcd_cpm.c` | 全局 `gcd_constant_current`/`gcd_nowQset`；`gcdWaveMultiplier()` 把 1..9 抽成**标量倍率**；`getChargeOfElectrode` 按模式取 `dim=N+1/N+2`，GCD 时 RHS 末两项 `±nowQset/evscale`，多算两行取 `Phiofelectrode_cc`。 |
| `pme.c` | 读 `CPMVoltageMode` 后设 `gcd_constant_current=(mode<=-1&&mode>=-9)`；波形块后 GCD 覆盖：`gcd_nowQset=GCDQ*gcdWaveMultiplier(|mode|,...)` 并把 `UserSetCurvePot` 清零（等价于 RHS 去掉 `UserSetPot`，故 `getPhiOfElectrode` 不用改）；矩阵按模式定 `dim` 并**严格校验文件大小**；GCD 时**不覆盖** `Phiofelectrode_cc`。 |
| `pme.h` / `gcd_cpm.h` | extern 与函数声明。 |

- **相位**复用 `index_potential`（每次求解 +1，且已在 `gcd_cpm_restart.dat` 里）→ GCD 断点续跑
  和"中途换波形"（重生成 itpgcd + `-cpi`）免费可用。
- **符号约定**：`UserSetPot>0` 组带 **`+nowQset`**（正 GCDQ → 该组带正电），与 CPM 一致。
  原始代码是相反的（`-nowQset`），已修正（`7ebc1b1`）。
- **矩阵**：GCD 需 N+2 逆矩阵，用 §15 的 `g_gcd_matrix -m2` 生成，`-cpmmatrix` 指定。
  大小不符会 fatal（`pme.c` 严格校验，顺带能发现"N+2 文件被 CPM 误读"）。

### 用法
```
# itpgcd: --curve-mode -8 --gcdq <Q> --tmpgcd <周期 ps>
mdrun_d -s run -deffnm run -ntmpi 4 -ntomp 1 -cpmmatrix <N+2 逆矩阵> ...
```

### 验证（2026-09-13）
- **对原始 GCD 二进制**（openelectrode2，N+2，Q=10）：`mode=-8, tmpgcd=2P` 复刻原版单峰三角；
  BulkOUT 前两步**逐位相同**，之后浮点混沌放大（相对差 ~1e-5）。
- **电荷跟随波形**：`mode=-2, Q=10, 周期 200` → 正极组总电荷 `0→+10→0→−10→0`，与 `+nowQset`
  逐点吻合（误差 ~1e-5），净电荷恒为 0。
- **符号**：恒定 `mode=-7, Q=10` → 正极组 `+10`、负极组 `−10`，`ave_pos_pot` 同号。
- **多 rank**：ntmpi 1/2/4 跑通；step 0 与单 rank 逐位相同，之后按并行 FFT 舍入混沌分叉。
- **CPM 回归**：MXENE `mode=7`（N+1）正常；openelectrode2 的 N+2 文件在 CPM 下现在会明确报错
  （原来被静默按 N+1 读）。

### 验证（2026-09-14，MXENE 生产体系 + 输出 + 续跑）
- **MXENE GCD**（`g_gcd_rawmatrix -m2` 生成的 N+2 矩阵，`mode=-8, Q=10, P=1.0`）：
  正极组电荷严格跟随波形（mode 8 双峰 `0→+8→+4→+4→+8→0`）。
- **多 rank**：`ntmpi1` vs `ntmpi4` 的 **step-0 电荷逐位相同**。
- **续跑**：跑 100 步 → `-cpi` 续 100 步，steps 100–200 与单次跑**逐点一致**（max diff 7.3e-5）。
- **波形**：`-1` 方波、`-3` 正弦、`-7` 恒定、`-9` 整流正弦在 openelectrode2 上均与解析预期一致。
- **输出（`99f9b96`）**：GCD 的 `BulkOUT.dat` 后两列改为**施加电荷(e)** 和**电流(e/ps)**（不再是设定电压），
  表头也按模式区分（`applied_charge/applied_current`）。电流是目标电荷对求解间隔（`freqCal*dt`）的有限差分。

### 输出
- GCD 的 `BulkOUT.dat`：前 3 列 = bulk / ave_pos / ave_neg（`ave_*` 为解出的电极电位），
  后两列 `set_pos/set_neg` 目前为 0（GCD 无设定电压）。
- **`out_charge.txt` 是"记录序"（record order），不是原子序**：`force.c` 里
  `ElectrodeQ[rec] = md->chargeA[atom_of_record(rec)]`（`force.c:804-812`）。分析电荷时
  要按 itpgcd 的记录顺序（`Extract_Electrode_Charges*.py` 即如此）。

## 15. `g_gcd_matrix` — 电极逆矩阵生成工具（2026-09-13 新增）

独立的 GROMACS 命令，从原始电极相互作用矩阵 A（`MatrixA.bin`，N×N float32）生成
模拟需要的逆矩阵，不再依赖 python/itptools。

```
g_gcd_matrix_d -f MatrixA.bin -o inv_MatrixA_cc.bin -m1
g_gcd_matrix_d -f MatrixA.bin -o invM2.bin        -m2 -control itpgcd.bin
```

| 选项 | 默认 | 作用 |
|---|---|---|
| `-f` | `MatrixA.bin` | 输入原始 A（N×N float32） |
| `-o` | `inv_MatrixA_cc.bin` | 输出逆矩阵（row-major float32） |
| `-m1` | | 常规 CPM 的 **N+1** 逆矩阵 `M1=[[A,-1],[1ᵀ,0]]` |
| `-m2` | | GCD 的 **N+2** 逆矩阵 `M2=[[A,-Dᵀ],[D,0]]` |
| `-control` | `itpgcd.bin` | `-m2` 用：读 `NUserSelectGrid` 和极性 |

- **极性**：`-m2` 从 itpgcd.bin 读 `UserSetPot` 符号 + `UserElectrodeID`，令
  `D[0]=UserSetPot>0 的电极原子`、`D[1]=<0`，**不是** itptools 那种"前一半/后一半"对半切；
  因此对任意电极排序符号都正确（MXENE 正极在原子序后半也 OK）。
- **精度**：内部用 GROMACS 自带 LAPACK（`matrix_invert`，`dgetrf/dgetri`）**双精度**求逆，
  输出回 float32。MXENE（N=7840）一次约 4 分钟。
- 代码：`src/tools/g_gcd_matrix.c`，注册在 `src/tools/CMakeLists.txt`。
- **验证**：`-m1` 与现有 MXENE N+1 逆矩阵相对差 6e-11；`-m2` 与已知 openelectrode2 N+2
  文件差 1e-7（float32 级）；MXENE `-m2` 跑 GCD，正极组 = `+Q`。
- 与 `itptools getGCD` 的区别：后者不读 itpgcd、按对半切分组，且输出是 `[M2; M2^{-1}]`
  两矩阵叠放，不能直接当 `-cpmmatrix`。

## 16. `g_gcd_rawmatrix` / `g_gcd_convert` / `cpm_scripts`（2026-09-13 新增）

### `g_gcd_rawmatrix` — 原始电极矩阵 A（itptools `matrix` 的移植）
从 `.gro`（前 N 个原子）用 Ewald 核（实空间 erfc 差 + 自能 + 可选 3DC slab + 显式 k 空间和）
算出 N×N 的 A，写 row-major float32（`MatrixA.bin`），即 `g_gcd_matrix` 的输入。

```
g_gcd_rawmatrix_d -f start.gro -n 7840 -o MatrixA.bin -k 28 38 280
```

| 选项 | 默认 | 说明 |
|---|---|---|
| `-f` | | 输入 `.gro`（坐标+盒子） |
| `-n` | | 电极原子数（前 N 个原子） |
| `-o` | `MatrixA.bin` | 输出原始矩阵 |
| `-cutoff` | 1.2 | 实空间 Coulomb 截断 (nm) |
| `-ewald` | **3.0967** | Ewald 系数 (Å⁻¹)。**项目用 3.0967**；itptools 内置默认是 0.2602844，别用错 |
| `-eta` | 1.979 | 高斯宽度参数 (Å⁻¹) |
| `-k` | 1 1 1 | k 空间网格（生产必须给，如 `28 38 280`） |
| `-3dc` | 1 | 3DC slab 修正（itptools 默认开） |
| `-txt` | | 额外输出文本 |

- **项目实际命令**（见 `data/MXENE/code.txt`、`data/test/MXENE/Generate_System.txt`）：
  `itptools matrix -s / -f start.gro -n 7840 -k [28,38,280] -ewald 3.0967 -binary 1 -conbine 0`
  （`-s /` 表示不用 tpr，所以不需要 `gmx`）。
- **验证**：用上述参数，openelectrode2 与 MXENE `10V_350K_7` 的输出与 legacy `MatrixA.bin`
  **逐位相同**（max diff = 0）。
- **性能**：OpenMP 并行 + itptools 的 `fast_cos/fast_erfc`（256 项正弦表）+ dx 缓存；
  MXENE（N=7840, k=28×38×280）16 线程约 **2.5 分钟**（最初单线程要 ~32 分钟）。
  注意：共享的 tools 编译循环不带 OpenMP 编译标志，本工具在 `CMakeLists.txt` 里单独加了
  `${OpenMP_C_FLAGS}`。
- 代码：`src/tools/g_gcd_rawmatrix.c`。

### `g_gcd_convert` — 二进制↔文本
```
g_gcd_convert_d -f MatrixA.bin -o MatrixA.txt -to-text [-nrow R] [-ncol C]
g_gcd_convert_d -f MatrixA.txt -o MatrixA.bin -to-bin
```
itptools `cvtBinaryToText` / `cvtTextToBinary` 的等价物。`bin→txt→bin` 逐字节相同。

### `cpm_scripts/` — python 辅助脚本（英文注释）
`Generate_Itpgcd_Bin.py`（生成 `itpgcd.bin`）、`itpgcd_bin_to_txt.py`、
`Extract_Electrode_Charges.py`、`Extract_Electrode_Charges_All_2.py`、
`Memristor_Analysis.py`、`Generate_Inverse_Matrix.py`（参考用，已被 `g_gcd_matrix` 取代），
附英文 `README.md`（含"记录序≠原子序"的坑）。

## 17. 并行化 `getChargeOfElectrode`（matvec）— 2026-09-13

### 问题
`Q = inv_MatrixA · V_extern`（O(N²)）原来在每个 rank 上**完全复制**：每个 rank 都读整份
245 MB 逆矩阵。nranks 份副本同时读 → 内存带宽饱和，`matvec` 时间**随 rank 增长**
（n1 0.494 → n4 0.534 → n8 0.798 s/10步），导致 **ntmpi8 比 ntmpi4 慢**（3.28× vs 3.58×）。
（用 `-resetstep 300` 排除热身后的稳态数据；注意之前"1.85×"是拿 `ntmpi1 ntomp4` 当基线，不公平。）

### 修复
- `getChargeOfElectrode` 增加 `t_commrec *cr` 参数；
- 每个 rank 只算**连续一段行** `[i0, i1)`（`i0 = rank*(nrow+nranks-1)/nranks`），
  然后 `gmx_sumd(nrow, ElectrodeCharge_ext, cr)` 归约，得到完整解；
- **精确无误差**：每行只在一个 rank 上算一次，归约时其它 rank 贡献 0 → 与旧实现逐位相同
  （已用 step-0 电荷验证，max diff = 0）。

### 实测（MXENE 10V_350K_7，1000 步，`-resetstep 300`，`ntomp1`，窗口 300–1000 步）
| ntmpi | 修复前 wall | 修复后 wall | 修复前 matvec/10 | 修复后 matvec/10 | 修复前加速 | **修复后加速** | ns/day |
|---|---|---|---|---|---|---|---|
| 1 | 324.1 | 325.2 | 0.494 | 0.498 | 1.00× | 1.00× | 0.93 |
| 4 | 90.6 | **61.6** | 0.534 | **0.139** | 3.58× | **5.28×** | 4.91 |
| 8 | 98.8 | **44.9** | 0.798 | **0.094** | 3.28× | **7.25×** | 6.74 |

- `matvec` 现在随 rank 缩小（0.498→0.139→0.094）。
- **ntmpi8 从"回退"变成 7.25×**（修复前 n8 比 n4 慢，现在 n8 明显更快）。

### 内存切分（`adf2eb2`）
矩阵装载改为**逐行流式读取**，每个 rank 只保留自己那段行 `[mat_row0, mat_row1)`（按同一公式
`rows_per=(nrow+nranks-1)/nranks`），`getChargeOfElectrode` 用 `(i-i0)` 索引本地行。
每 rank 矩阵内存从 `dim²` 降到约 `dim²/nranks`（MXENE N+1：245 MB → 245/nranks MB），
对真实 MPI（每节点一个进程）有意义。**逐位一致**（step-0 电荷 max diff = 0），运行时间不变
（thread-MPI 下进程总内存仍 ~245 MB + 开销，未出现 nranks×245 MB 的膨胀）。

### 通讯不是瓶颈
CPM 路径每步只有 3 次 ~7840 doubles 的 `gmx_sum`（`PotRealTemp`、`PotRec`、`ElectrodeQ`）
+ 标量；PME 标准通讯（redist/FFT）~4.5 s/700 步。归约开销相对总时长可忽略。
真正的问题是**冗余内存访问**，不是 MPI 通讯。

### ntmpi 扩展曲线（MXENE 10V_350K_7，1000 步，`-resetstep 300`，`ntomp1`）
| ntmpi | wall(s) | 加速 | ns/day | pot/10 | matvec/10 | force/10 |
|---|---|---|---|---|---|---|
| 1 | 310.3 | 1.00× | 0.98 | 0.809 | 0.491 | 2.895 |
| 2 | 94.3 | 3.29× | 3.21 | 0.399 | 0.245 | 0.519 |
| 4 | 57.8 | 5.37× | 5.23 | 0.262 | 0.131 | 0.302 |
| **8** | **42.6** | **7.28×** | **7.10** | 0.150 | 0.080 | 0.176 |
| 16 | 59.2 | 5.24× | 5.10 | 0.123 | 0.128 | 0.151 |

- **n8 是本机（16 核）最优（7.28×）；n16 回退到 5.24×。**
- **CPM 代码在 n16 仍在缩小**（pot 0.150→0.123、force 0.176→0.151），所以 n16 回退**不是 CPM 的锅**；
  回退在**非-CPM 的 PME**（PME mesh 39.6→54.4 s，DD 通信/负载）；系统偏小（683 原子/rank）。
- CPM 里仅剩的**被每 rank 复制**的工作是倒空间插值 `getPhiKOfElectrodeDist`（每个 rank 遍历
  全部 7840 个站点，只有本地 grid core 有贡献），拟合约占 **pot 的 9%**（总时间 ~2.4%），
  可按站点切分但 ROI 很低。
- **结论**：CPM 已基本并行干净（pot/matvec/force 都能到 n16）；要在超算推更多 rank，
  需要**更大的体系**（每 rank 原子数够多）摊薄 DD 开销，或调 DD 参数
  （`-dd`、`-dlb`、`fourierspacing`、`nstlist`）。
- 另：`ntmpi` 与 `ntomp` 争抢同一批核心；本机建议直接 `ntmpi8 ntomp1`。
  （GROMACS 自身 PME 的 OpenMP 在 ntomp>1 下逐位一致，但 CPM 循环目前仍是每 rank 单线程；
  给它们加 OpenMP 需要处理 `__thread` 状态与 OpenMP worker 不共享的问题，风险较大，暂缓。）
