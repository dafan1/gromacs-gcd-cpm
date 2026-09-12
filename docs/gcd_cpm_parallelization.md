# GCD/CPM 多 rank 并行化计划

> 目标：让修改版 GROMACS 4.6.1 的 GCD/CPM 恒电势算法支持 `-ntmpi N`（thread-MPI / 区域分解）多 rank 运行，且数值与单 rank 一致。
> 现状：`-ntomp N`（单 rank OpenMP）正常；任何 `-ntmpi N`（N>1）立即出现不合理的力/速度/位置并崩溃。

---

## 改造约定（强制）

1. **原来的代码一律注释掉，不能删除。** 所有被替换/改写的原始语句保留为注释，便于对照和回退。
2. 新增的并行逻辑与注释掉的旧逻辑相邻放置，必要时用 `/* [parallel] ... */` 标注。
3. 每个 Phase 独立可编译、可回退。

---

## 0. 构建环境

- `build/CMakeCache.txt`：`GMX_THREAD_MPI=ON`、`GMX_OPENMP=ON`。
- thread-MPI 的多个 rank 是**同一进程内的 pthread，共享地址空间**。
- `PAR(cr)` = `cr->nnodes > 1`；`DOMAINDECOMP(cr)` = `(cr->dd != NULL) && PAR(cr)`。
- 每 rank 拥有空间子域：home atoms = `[md->start, md->start + md->homenr)`。

---

## 1. 根因

GCD/CPM 代码按"单进程、单 rank、全局原子下标、所有原子本地"的假设编写，与并行模型冲突：

1. **共享可变状态**：函数 `static` 与文件级全局在 thread-MPI 下被所有 rank 共享。
   - `src/mdlib/pme.c:4119-4147`、`pme.c:4684`（`static atcForSpline`）
   - `src/mdlib/force.c:74-78`（全局 `ElectricField/ONE_4pi_eps/ThreedOrThreedc/GCDPstep/GCDQ`）、`force.c:471-495`
   - `src/mdlib/gcd_cpm.c` 全部函数的 `static` 缓冲与 `bFirst`
2. **全局原子下标 vs DD**：把 `0..NUserSelectGrid-1` 当电极、其余当体相，直接 `atc->q[i]/x[i]/f[i]`。
3. **缺跨 rank 归约**：`PotReal`、`ElectricField`、`getPhiOfBulk` 只统计本 rank。
4. **倒空间电势来自分布式网格**：`getPhiKOfElectrode` 只读本 rank 的 pmegrid 子块。
5. **电极电荷全局求解/写回**：`getChargeOfElectrode` 假设所有电极原子本地，无通信。

---

## 2. 判定标准（G / R / L / M）

| 标签 | 含义 | 处理 |
|---|---|---|
| **G 全局唯一** | 逻辑上系统只有一份，所有 rank 必须持有相同值 | 各 rank 各存一份、值相同；或 rank0 算完 `gmx_bcast` |
| **R 归约** | 各 rank 只能算部分和（对本 rank 原子/网格） | 局部累加 → `gmx_sum`/`gmx_sumd`/`gmx_sumi` 成 G |
| **L 本地私有** | 每 rank 自己的临时/工作/计数器，互不影响 | 放进 per-rank context，杜绝共享 static |
| **M 主输出** | 文件/屏幕 I/O | 只 `if (MASTER(cr))` 执行 |

**铁律**：`gmx_sum*`/`gmx_bcast` 是集合操作，所有 rank 必须按相同顺序调用，不能放进 `if (MASTER(cr))` 或"只 owning rank"分支里。

---

## 3. 总路线图

```
Phase 0  准备：回归基线、诊断打印、明确范围
Phase A  消除共享可变状态（去 static/全局）
Phase B  实空间全局量归约（PotReal / ElectricField / bulkpot）
Phase C  倒空间电极电势 PotRec（网格收集）
Phase D  实空间电极→体相力搬回 PP 侧
Phase E  输出/统计归口（master-only + 必要归约）
Phase F  分离 PME 节点（可选，最后）
Phase G  验证与性能
```

先完成 **A + B + D + C + E** 即得到"真正并行且数值正确"的版本；F 为可选优化。

---

## 4. 详细任务清单

### Phase 0 — 准备与回归基线

**环境**
- 构建产物：`build/src/kernel/mdrun_d`（double precision，4.6.7）。
- 测试体系：`data/test/openelectrode2`（6580 原子、1360 电极点、3DC/PME/Verlet、1000 步）。
- 复现目录：`/tmp/gcd_phase0`（拷入 `run.tpr` + 三个 bin 文件）。
- 对比脚本：`build/phase0_cmp.py`（比较两个 .gro 的逐原子最大坐标偏差）。

**基线结果（2026-09-12）**
| 运行 | 结果 |
|---|---|
| `-ntmpi 1 -ntomp 1` | 正常，89 s/1000 步 |
| `-ntmpi 1 -ntomp 2` | 与单线程**逐位相同**（max coord diff = 0）→ OpenMP 无问题 |
| `-ntmpi 2 -ntomp 1` | 跑完但轨迹 max coord diff = **4.5 nm**（盒子 z=48 nm）→ 结果严重错误 |
| 日志 | GCD 参数被 2 个 rank 各打印一次，证实两 rank 都进入 GCD 代码 |

> 注：该测试体系多 rank 表现为"结果错误"而非 NaN 崩溃；用户真实体系会直接崩溃。两者根因相同。

- [x] 0.1 选一个小体系（`data/test/openelectrode2`）。
- [ ] 0.2 单 rank 跑 N 步，dump 中间量用于对照：
  - [ ] `PotReal[]`、`PotRec[]`、`Pot3dc[]`
  - [ ] `externElectrodePot[]`、电极电荷 `Q[]`
  - [ ] `force_callz` 力增量
  - [ ] `externBulkPot`、`Phiofelectrode_cc[0/1]`
  - [ ] 总能量、RMS 力
- [ ] 0.3 在 `gmx_pme_do` 入口打印 `cr->nnodes / cr->nodeid / md->start / md->homenr / pme->nnodes / pme->nthread`，确认多 rank 行为。
- [ ] 0.4 明确范围决策：
  - [ ] 第一版是否接受 `-npme 0`（不支持分离 PME 节点）？建议：是。
  - [ ] 是否接受并行归约带来的 ~1e-6 浮点差异？建议：是。

### Phase A — 消除共享可变状态（前提，先做）

**已实施（2026-09-12）：采用 `__thread`（thread-MPI 一个 rank 一个 pthread，TLS 天然 per-rank）。**
- 新增宏 `GMX_GCD_THREAD_LOCAL`（定义于 `include/pme.h`），原 `extern` 声明与 `force.c` 定义同步加 TLS。
- `pme.c` `gmx_pme_do`、`force.c` `do_force_lowlevel`、`gcd_cpm.c` 各函数的 GCD `static` 全部改为 `static GMX_GCD_THREAD_LOCAL`；原始声明保留为注释。
- 编译通过；单 rank 结果不变（单 rank 下 TLS 等价 static）。
- 多 rank 仍数值错误（DD 归约/索引未修），但共享状态互相覆盖问题已消除。

**DD 下实测索引事实（诊断打印，`data/test/openelectrode2`，2 rank）：**
```
[GCD rank] nodeid=0 nnodes=2 start=0 homenr=3286 natoms_force=5384 NelectrodeAtom=1360
[GCD rank] nodeid=1 nnodes=2 start=0 homenr=3294 natoms_force=5379 NelectrodeAtom=1360
```
- `md->start = 0`（DD 下始终为 0）；home 原子在本地数组 `[0, homenr)`，通信原子在 `[homenr, natoms_force)`。
- 局部下标 ≠ 全局下标：需 `cr->dd->gatindex[local]` 取全局号（`DOMAINDECOMP(cr)` 时）。
- 电极原子全局号 `0..NUserSelectGrid-1` 按空间位置分散在各 rank。

- [x] A.1 per-rank 机制（改用 TLS 宏，改动更小）。
- [x] A.2 `pme.c` `gmx_pme_do` statics 迁 TLS。
- [x] A.3 `force.c` `do_force_lowlevel` statics 迁 TLS。
- [x] A.4 `force.c` 文件级全局迁 TLS（`pme.h` extern 同步）。
- [x] A.5 `gcd_cpm.c` 各函数 statics 迁 TLS。
- [x] A.6 文件各 rank 各读一次，状态独立。
- [x] A.7 编译通过。
- [x] 验收：单 rank 不变；多 rank 不再因共享 static 崩溃（数值待 B/C/D 修正）。

### Phase B — 实空间全局量归约

- [ ] B.1 `PotReal`：循环只扫 `md->start .. md->start+md->homenr-1` 的**非电极**原子，累加到本 rank `PotReal[]`；`gmx_sum(NUserSelectGrid, PotReal, cr)`。
  - 位置：`gcd_cpm.c` `getPhiOfElectrode`（体相实空间求和）。
- [ ] B.2 `ElectricField`（3DC）：`force.c:517-522` 的 `ThreeDCZtemp1` 改为 `gmx_sumd` 后再算。
- [ ] B.3 `getPhiOfBulk`：`bulkpot` 与 `loopN`（计数）都 `gmx_sumd`，再相除。
- [ ] B.4 电极电荷：`gmx_sumd` 后各 rank 的 `externElectrodePot` 一致，各自做同一 matvec 得相同 `Q[]`（或 rank0 算 + `gmx_bcast`）。
- [ ] B.5 全局电极电荷写回本地 `chargeA`：确认 `md->chargeA` 索引约定（全局下标 vs `start` 偏移），统一处理。
- [ ] 验收：单 rank 与多 rank 的 `PotReal`、`ElectricField`、`bulkpot` 逐点一致（打印对比）。

### Phase C — 倒空间电极电势 `PotRec`

- [ ] C.1（推荐先做，简单正确）PME 反 FFT 后，把分布式电势网格汇聚成完整网格：
  - [ ] 每 rank 分配 `full[nkx*nky*nkz]`，清零；
  - [ ] 把本地 `pmegrid` 的**核心区**（不含 halo，用 `pmegrid_start_ix/iy/iz` 与 `pme->nnx/nny/nnz` 定位）拷入；
  - [ ] `MPI_Allreduce(SUM)`（注意 halo/overlap 不重复计数）；
  - [ ] 串行调用现有 `getPhiKOfElectrode` 得到 `PotRec[]`。
  - 代价：每步一次全网格 allreduce（典型 100³ ≈ 4 MB）。
- [ ] C.2（优化，可选）分布式插值：每个电极点由"拥有其基础网格索引"的 rank 用本地网格（含 halo）算完整 4×4×4 插值，再 `gmx_sum(NUserSelectGrid, PotRec, cr)`。
- [ ] 验收：单 rank 与多 rank 的 `PotRec[j]` 逐点一致。

### Phase D — 实空间电极→体相力搬回 PP 侧

- [ ] D.1 把 `force_callz` 从 `gmx_pme_do` 移到 PP 侧（`do_force_lowlevel` 第二次 PME 之后），直接操作 PP 力数组（`f + md->start`），不用 PME 重排缓冲 `atc->f`。
- [ ] D.2 循环本 rank home bulk atoms；对每个原子遍历全部 `NUserSelectGrid` 个电极点（位置 `UserSelectPosition`、电荷 `chargeA[j]` 全局已知）。力只依赖该原子自身与全部电极，无需通信。
- [ ] D.3 PBC 最小镜像用全局 box，与单 rank 一致。
- [ ] 验收：单 rank 与多 rank 的力增量逐原子一致。

### Phase E — 输出/统计归口

- [ ] E.1 force.c:628-633（每个电极点电荷 `printf`）：加 `if (MASTER(cr))`；复位 `ElectrodeQ_avg` 在所有 rank 都做。
- [ ] E.2 pme.c:5024-5028（`BulkOUT.dat`）：`externBulkPot` 先 `gmx_sumd`；写文件加 `if (MASTER(cr))`。
- [ ] E.3 其余自定义输出统一改 `if (MASTER(cr))`，优先改用 `fplog`（本身 master-only）。
- [ ] E.4 确认所有 `gmx_sum*` 在输出判断之外、所有 rank 都执行。
- [ ] 验收：多 rank 输出与单 rank 数值一致，且无重复/交错写入。

### Phase F — 分离 PME 节点（可选，最后）

- [ ] F.1 第一版检测 `cr->npmenodes > 0` 时 `gmx_fatal`，提示用 `-npme 0`。
- [ ] F.2（后续）把 `PotRec[]`、`PotBulk`、电极电荷经现有 PME↔PP 通信（`gmx_pme_send_force_vir_ener` / `gmx_pme_receive_f`）传回。

### Phase G — 验证与性能

- [ ] G.1 `-ntmpi 1/2/4` 各跑相同步数，比较 §0.2 全部中间量、总能量、RMS 力差。
- [ ] G.2 检查能量守恒漂移、温度、轨迹、无 NaN。
- [ ] G.3 组合测试 `-ntmpi N -ntomp M`。
- [ ] G.4 测扩展性：记录单步墙钟时间随 rank 数变化。

---

## 5. 变量分类总表

### 5.1 force.c `do_force_lowlevel`

| 变量 | 类别 | 说明 |
|---|---|---|
| `NelectrodeAtom, NelectrodeAtomOuter, NelectrodeAtomInner, CalcQfreq, OutQfreq, Nlayer` | **G** | itpgcd.bin 配置 |
| `GCDQ, GCDPstep, ThreedOrThreedc, ONE_4pi_eps` | **G** | 只读全局 |
| `ElectricField` | **R** | 现只累加本 rank，需 `gmx_sumd` |
| `ThreeDCZtemp1, ThreeDCZtemp` | **R** | 局部部分和 |
| `ElectrodeQ, ElectrodeQ_avg` | **G** | 全局电极电荷 |
| `Qlow, Qupper, Qlow1, Qupper1` | **G** | 由 `ElectrodeQ` 求和 |
| `bFirst, bCalculatQ, CalcQcounter, bOutQ, OutQcount, bFirstInitQLayer, ncountCalQ, eachLayer` | **L** | 状态/计数器 |
| `QlowLayer, QupperLayer, QlayerOut` | **L** | 未用死缓冲，建议删 |
| `md->chargeA[0..NelectrodeAtom-1]` | **G** | 全局电极电荷 |

### 5.2 pme.c `gmx_pme_do`

| 变量 | 类别 | 说明 |
|---|---|---|
| `UserSelectPosition, UserSetPot, UserElectrodeID, inv_MatrixA, MatrixA, boundary, boundary2, rcutoff, NAllAtoms, NUserSelectGrid, freqCal, freqOut, CycleDivision, CycleStartInt/EndInt, CPMVoltageMode, CycleStart/EndPosition` | **G** | 文件配置 |
| `UserSetCurvePot` | **G** | 由 `index_potential` 算出的波形 |
| `indexPos, indexNeg, idxPos, idxNeg` | **G** | 由 `UserSetPot` 分类得出 |
| `potElectrodeOut, potElectrodeRealOut, potElectrodeRecOut` | **G** | 电极电势 |
| `externPot, externPotReal, externPotRec, externElectrodeCharge` | **G/L** | 电极级 |
| `allElectrodePot, externAllElectrodePot` | **G/L** | rerun 用 |
| `externBulkPot, potBulkOut` | **R** | 网格求和 |
| `externAvePosPot, externAveNegPot, PosUserSetOutputAve, NegUserSetOutputAve, avePosPot, aveNegPot` | **G** | 电极量累积 |
| `Phiofelectrode_cc, PosUserSetOutput, NegUserSetOutput` | **G** | 电极平均 |
| `bFirst, bFirst1, ncount, ncountCalPot, bOutputPot, index_potential, CycleCurrentPercentage*` | **L** | 状态/计数器 |
| `accumPos, accumNeg, accumPosUserSet, accumNegUserSet, UserSetPotMultiplier` | **L** | 函数内局部量 |
| `atcForSpline` | **L** | per-rank 工作对象 |
| `BulkPotOut, debug_BulkPot, ElectrodePotOut` | **M** | master-only 文件 |

### 5.3 gcd_cpm.c

| 函数 / 变量 | 类别 | 说明 |
|---|---|---|
| `getPhiOfElectrode`: `natoms, order, nx…, spacing…, eta, rlist` | **G** | 几何/配置 |
| `PotReal`（含 `PotRealTemp`） | **R** | 本 rank 体相求和 → 归约 |
| `PotRec` | **R/G** | 分布式网格插值 → 收集/归约 |
| `Pot3dc` | **G** | 只依赖电极点坐标 |
| `getChargeOfElectrode`: `ElectrodeCharge_ext, VectorB_ext` | **L→G** | 局部工作；结果 `Q` 为 G |
| `force_callz`: `natoms, order, nx…, alpha, eta, rcutoff2, sqrtM_PI` | **G** | 配置/派生常量 |
| `force_callz` 力累加 | **L** | 只改本 rank 原子 |
| `getPhiOfBulk`: `boundary_low/top, calnz, loopN, bulkpot` | **R** | 网格求和 + 计数 |
| `getPhiOfElectrodeRerun`: `allElectrodePot` | **L→G** | 局部工作，结果为 G |

---

## 6. 逻辑归属

**全局逻辑（G）**
1. 读配置：`itpgcd.bin`、`inv_MatrixA_cc.bin`、`MatrixA.bin`
2. 组装 `externElectrodePot = UserSetCurvePot − (PotReal+PotRec+Pot3dc)*potUnit`
3. 电极电荷 `Q = A⁻¹·V`
4. 波形 `UserSetCurvePot`
5. `Phiofelectrode_cc`、`Pos/NegUserSetOutput`
6. bulk 平均电势（先归约）
7. 所有输出

**并行逻辑（L，按 home atoms 拆，最后 R 归约）**
1. `PotReal` 实空间求和
2. `force_callz` 电极→体相力
3. 3DC `ElectricField`
4. `getPhiOfBulk` 网格求和
5. `PotRec` 网格插值
6. `gather_f_bsplines`（PME 本来已并行）

---

## 7. 风险与回退

| 风险 | 说明 | 缓解 |
|---|---|---|
| C.1 halo/overlap 去重错误 | 最容易出隐蔽错误 | 对照 `pmegrid_start_*`/`nnx`；单 rank 数值校验 |
| `md->chargeA` 索引约定不一致 | force.c 用全局下标，`gmx_pme_do` 内 `atc->q = chargeA+start` | 动手前先确认并统一 |
| 电极原子在 DD 下的分布/写回 | 电极可能跨域 | Phase B.5 明确 owning rank 写本地槽 |
| 归约浮点差异 | 求和顺序改变 | 验收用相对误差容差（~1e-6） |
| 集合通信顺序不一致 | 死锁 | 所有 `gmx_sum*` 放在无条件路径 |

**回退**：每个 Phase 独立提交/可编译；Phase A 后即使数值未完全正确也应不崩，便于逐步定位。最终若并行版不稳定，可加"多 rank 时报错要求 `-ntmpi 1`"作为安全兜底。

---

## 8. 验收标准

- [ ] `-ntmpi 1 -ntomp N` 与 `-ntmpi N -ntomp 1` 均可正常完成。
- [ ] 多 rank 与单 rank 的 `PotReal/PotRec/Pot3dc/Q/力增量/bulkpot` 在容差内一致。
- [ ] 总能量、温度、压力轨迹一致；无 NaN。
- [ ] 输出文件内容与单 rank 一致，无重复/交错。
- [ ] 单步时间随 rank 数下降（验证确实并行）。
