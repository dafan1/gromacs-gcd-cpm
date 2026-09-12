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
