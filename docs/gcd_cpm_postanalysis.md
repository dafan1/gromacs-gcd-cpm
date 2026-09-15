# GCD/CPM 通用后处理工具集 — 设计计划

> 目标：把 `post/` 里那套（108 个 C 文件 + 2020 C++ 版）离子液体/受限电解质分析代码，
> 整合进特制版 GROMACS 4.6.7，改造成**通用、可组合、可复现**的后处理工具。
> 本文是设计计划（不动代码）；实施时遵循 `AGENTS.md`：原代码注释保留、每阶段可编译可回退。
> 状态：设计已定稿，待开工。
>
> **用户手册（英文）见 [`gcd_cpm_postanalysis_manual.md`](gcd_cpm_postanalysis_manual.md)。**

---

## 1. 背景与问题

现有分析代码（`post/gmx_post/`）能算密度、RDF、能量、VACF/MSD、离子对寿命、取向等，
但**对象选择被写死**，换个体系就要改代码。量化如下（108 个 `.c`）：

| 写死项 | 出现次数 | 后果 |
|---|---|---|
| `MSD_charge_para.dat`（残基名、原子数、逐原子数目/电荷/质量权重、HB 原子号、LJ 参数） | 291 | 对象、权重、力场全锁死 |
| `atNCM[3][6][100]` 固定数组 | 多处 | 最多 6 类分子 × 每分子 100 原子 |
| `nm1=840` / `nStart1=0` / `tN1=1` | 每程序 | 分子数、起始原子、类型写死 |
| `99999` / `100000` 帧缓冲 | 240 | 长轨迹溢出/爆内存 |
| `load_positionCenter` 各自复制 | 347 | 同一逻辑抄了 100 遍 |
| 输出文件名 | 每程序 | 不能并行跑多体系 |

根因：`-tN1` 只是在写死的参数文件里选“第几类分子”，自由度极低。

**通用化本质**：把“对象是谁、怎么加权、在哪、算什么、怎么随时间/空间组织”全部从代码
挪到 **命令行 + index + 拓扑**。

---

## 2. 设计原则

1. **后处理独立工具**，注册进 `src/tools/`（沿用 `g_gcd_*` 的位置与安装方式）。
2. 蓝本用 `post/gmx_post` 的 **4.6 C 分析库 API**（`parse_common_args` / `read_first_frame` /
   `read_next_frame` / `get_index` / `read_tps_conf`），能直接编译。
3. **选择模型借 `post/2020_index_post` 的设计**（index 组 + 拓扑推断分子）——这是唯一被
   验证过、能摆脱 `MSD_charge_para.dat` 的思路。
4. **单一万能驱动 + 在线专用工具**。
5. **单遍多观测量**：一次读轨迹算多个量。
6. 每阶段可编译、可回退；被替换的旧代码保留注释。
7. 兼容旧用法：`MSD_charge_para.dat` 保留为**可选高级输入**，默认路径不读。
8. **零物种硬编码**：对象完全由 index 组 + 拓扑 + 命令行参数定义；全原子、残基、粗粒 bead
   一律同等对待。任何功能都不得写死物种名/原子名/原子号/分子数。

---

## 3. 核心抽象

### 3.1 对象选择模型（解决“种类读取/非排序 index”）

```
对象 = (组, 分子粒度, 中心权重, 种类标签)
```

| 维度 | 旧做法 | 新做法 |
|---|---|---|
| 选哪些原子/分子 | `MSD_charge_para.dat` + `-tN1` | `-ref/-sel/-sel2`（index 组名/编号） |
| 每分子含多少原子 | 参数文件写死 | `-molmode topology\|residue\|atoms N\|atom` |
| 中心权重 | 参数文件逐原子写死 | `-com number\|charge\|mass\|geom`（质量/电荷取自拓扑） |
| 特殊权重（可选） | 强制文件 | `-weights file`（可缺省） |
| 种类拆分 | 无 | `-split-by moltype\|resname\|group` |

**拓扑驱动（默认、最稳）**：从 `.tpr` 的 `gmx_mtop_t`（`mtop->mols` 与 4.6 的原子遍历接口
`gmx_mtop_atomloop_all_*`）建立 **全局原子 → (分子序号, 分子类型, 分子内原子号)** 映射，
与 index 顺序无关。index 组只负责“选中哪些原子”，再按映射归并成**完整分子**。

- `-molmode residue`：保留旧行为（连续 `resind` 推断），用于无 tpr 的场合。
- `-molmode atoms N`：用户指定每分子原子数。
- `-molmode atom`：每原子独立对象。
- 部分分子策略：`-partial error|ignore|fragment`（默认 `error`）。

### 3.2 几何布尔组合（解决复杂空间选择）

用**布尔表达式 + 命名区域**，支持 `+`（并）、`&`（交）、`-`（差）、括号：

```
-region 'up    = slab(z,  3, 5)'
-region 'down  = slab(z, -5, -3)'
-region 'both  = up + down'                          # 电极板狭缝上下两块
-region 'pore  = cyl(z, 0 0, 1.0) & slab(z, 0, 8)'   # 孔 ∩ slab
-region 'free  = box(all) - both'                    # 排除电极区
```

**基元**（均可指定轴向向量或两原子定义，支持倾斜界面）：
`slab(轴, lo, hi)`、`box(lo, hi)`、`sphere(中心, r)`、`cyl(轴, 中心, r[, r2])`、
`halfspace(轴, 平面, 方向)`。

- 编译成扁平操作表（AST → 指令序列），逐分子中心求值一次（分子级观测量），性能可控。
- 每个命名区域独立输出；可只输出某个区域或全部。

### 3.3 坐标系与中心/轴

柱坐标 `(r, φ, z)` 需要 **轴 + 轴上一点（或 r,φ 平面内的中心）**；球坐标 `(r, θ, φ)` 需要 **球心**。
中心/轴的来源有三种，且都要能表达：

| 来源 | 写法 | 说明 |
|---|---|---|
| 显式常量 | `-cyl-center 1.5 1.5` `-cyl-axis z`；`-sph-center 1.5 1.5 2.0` | 固定不动 |
| 由原子/组定义 | `-cyl-center-group PORE`、`-sph-center-group PORE` | 每帧取该组质心，可**跟随**移动/变形 |
| 由向量或两原子定义轴 | `-cyl-axis 0 0 1` 或 `-cyl-axis-atoms 12 45` | 支持倾斜轴 |
| 复用区域基元 | `cyl(轴, 中心, r)` 自带的中心/轴 | 与几何选择共用一套定义 |

还需区分两种参考系：

- **全局坐标系**（`-frame global`，默认）：原点/轴固定，如相对电极法向。
- **局部分子坐标系**（`-frame local`）：每个对象自带原点/朝向，用于局部 RDF、单分子取向等。

`-coords cart|cyl|sph` 选坐标系；中心/轴/参考系一并写进输出 `.meta`，保证可复现。

### 3.4 输出维度模型（关键）

**输出维度 = 用户为该分析显式声明的空间轴数量 +（时间/滞后维）。不是所有维度都输出。**

- 每个空间坐标：要么“分 bin 输出”，要么“积分掉（不出现在结果里）”。
- 时间维：`-reduce avg` 时被平均掉（不出现）；`-reduce acf|msd|survival` 时以 **lag** 出现；
  或 `-reduce none` 保留逐帧。
- 未在 `dims` 中列出的空间轴 = **在该区域内积分掉**（这是设计，不是遗漏）。

于是常见需求都是同一模型的特例：

| 需求 | 写法 | 输出秩 |
|---|---|---|
| 单个数据（全局标量） | `dims=none` + `reduce=avg` | 0（一个数） |
| 标量随时间的曲线 | `dims=none` + `reduce=none` | 1（t） |
| 一维密度剖面 | `dims=z` + `reduce=avg` | 1（z） |
| 密度随时间的二维 | `dims=z` + `reduce=none` | 2（t×z） |
| 二维面密度 | `dims=x,y` | 2（+t） |
| 柱/球坐标三维 | `dims=r,phi,z` / `dims=r,theta,phi` | 3（+t） |
| VACF 按 z 分区 | `dims=z` + `reduce=acf` | 2（lag×z） |

**一次运行内不同观测量可用不同维度**（例如同时输出“z 剖面密度”和“总电荷标量”），
用多条 `-out` 规格表达：

```
-out 'dens=density  region=both dims=z     reduce=avg'
-out 'totq=charge   region=both dims=none  reduce=avg'
-out 'acf =current  region=free dims=z     reduce=acf'
```

### 3.5 观测量 + 时间处理（可插拔）

每个 `-out` 规格选择一个观测量与一种时间处理：

```
observable: density | charge | mass | dipole | current | force | efield | energy | rdf | cn | bond | orient
reduce:     avg | none | acf | msd | survival
corr:       none | velocity | dipole | current
```

- `density/charge/mass/cn` → 帧平均（`reduce=avg`）。
- `dipole/current/efield` → 对接 GCD/CPM 电极电荷/电流/电场。
- `energy/force` → 配对核（LJ + Coulomb）。
- `rdf/cn/orient` → 结构核（含柱/球坐标）。
- `bond` → 键/缔合判据（见 §3.6；氢键、离子对、配位、团簇都是它的特例）。
- `reduce=acf|msd|survival` → 时间相关核，额外产生 lag 维。

### 3.6 键 / 缔合判据（不止氢键）

旧代码里的 `hbond`、`ion_pair`、`free/bound`、`clust`、`pair_dist` 本质是**同一个配对判据**
的不同外壳。统一成一个可配置模块 `observable=bond`：

**两类键**

- **拓扑键**（`-bond-kind topology`）：从 `.tpr` 的 `idef.ilist[F_BONDS]`（及约束）枚举化学键，
  逐帧算键长，检测断裂/生成 → 键长分布、断键/成键事件。用于键重排/反应。
- **几何缔合**（`-bond-kind contact | coordination | hbond`）：按几何判据把两个对象判为“成键/缔合”。

**几何判据参数**

| 维度 | 选项 | 说明 |
|---|---|---|
| 度量 | `-bond-metric com \| atom \| nearest` | 质心-质心 / 指定原子 / 最近原子对 |
| 距离壳 | `-bond-shell rmin,rmax`（可多条） | 多壳 → CIP / SIP / AGG 分类 |
| 方向 | `-bond-atoms` + `-bond-angle` | 氢键 D–H···A 角；也用于有向粗粒离子 |
| 配位数 | `-bond-count N` | 达到 N 个近邻才算（配位键/溶剂壳） |
| 物种矩阵 | `-bond-cutoff-matrix` | A-A / A-B / B-B 各自截断 |
| 持久性 | `-bond-persist` | 输出驻留/存活（配合 `reduce=survival`） |

- **氢键** = `kind=hbond` 特例（`-bond-atoms` 给 D/H/A + `-bond-angle`）。
- **离子对 / 自由-结合 / 团簇** = 同一判据的输出视图：
  - 配对比例随时间、CIP/SIP/AGG 分类（多壳）
  - 寿命/存活函数（`reduce=survival`）
  - 团簇尺寸分布（连通分量，`-bond-network`）
  - 键长 / 配位数分布

**粗粒离子液体（你的 MXene 体系）**：每个粗粒离子是一个分子（可能含多 bead），
用 `-bond-metric nearest`（或 `com`）+ `-bond-cutoff-matrix` 给出阳-阴截断，
即可得到阳阴缔合比例、CIP/SIP、寿命、缔合网络；`-bond-atoms` 可指定特定 bead 参与判定。
拓扑键则给出分子内 bead 的连接与键长。

> **通用性要求**：以上对**任意对象**成立——任意 index 组、任意分子粒度（全原子/残基/粗粒 bead）、
> 任意 moltype。拓扑键从 `.tpr` 通用枚举（所有 moltype 的 `F_BONDS`/`F_CONSTR`/…），
> 几何缔合对任意两对象成立；**代码中不得出现任何物种名、残基名、原子名或固定原子号的硬编码**。
> 氢键、离子对、配位、团簇都只是这套通用判据的配置实例。

### 3.7 输出格式（自描述文本 + `.meta`）

主文件：
```
# gcd_analysis v1
# cmd: g_gcd_analysis -f run.trr -s run.tpr -n index.ndx ...
# git: <hash>   date: <iso8601>
# input: run.trr run.tpr index.ndx
# frames: 0..1000 step 1
# coords: cyl   center: 1.5 1.5   axis: 0 0 1   frame: global
# dims: z 100 0 8 | t 500 0 500
# value: <Jz> (e*nm/ps)
<数据，行优先展平>
```

- `dims` 只列出该输出**实际分箱的轴**；未列出的空间轴已积分掉。
- `coords/center/axis/frame` 仅在使用柱/球或局部坐标系时出现，保证可复现。

配套 `<out>.meta`（JSON 或 key=value）描述：网格各维（名字/类型/`nbin`/`low`/`up`）、坐标系与中心/轴、
单位、命名的区域表达式原文、`-out` 规格、参数、命令行与 git。供 Python loader 直接 reshape。
大数组可选 `-binary`。

---

## 4. 架构

```
src/gmxlib/gcd_analysis.{c,h}      核心库（唯一真源，I/O 无关）
    ├─ 选组 / 拓扑推断分子 / species 标签
    ├─ PBC 展开（pbc_dx / 拓扑）
    ├─ 中心（number/charge/mass/geom）
    ├─ 区域表达式解析与求值（并/交/差）
    ├─ 坐标变换 + N 维分箱（动态分配）
    ├─ 邻域搜索 / 配对
    ├─ 键/缔合判据（拓扑键 + 几何判据）/ 连通分量（团簇）
    ├─ 时间相关（VACF/MSD/ACF/survival）
    └─ 自描述输出 + .meta

src/tools/g_gcd_analysis.c          万能驱动（后处理）
src/tools/g_gcd_electrode.c          电极原始数据（mdrun 落盘）分析器
src/mdlib/gcd_cpm_dump.{c,h}         运行时原始数据落盘（受开关控制，仅写文件）
```

- **I/O 抽象成帧回调**：核心库不直接读轨迹，输入是“每帧回调”，因此**离线与在线共用同一内核**。
- **全动态分配**：按实际帧数/分子数分配，消灭固定缓冲。
- **OpenMP**：O(N²) 核（RDF/能量）per-thread 累加 + 归约（参考 `g_gcd_rawmatrix`）。
- **单遍多观测量**：多条 `-out` 规格在一次读轨迹中同时累积（如 density + charge + rdf）。

---

## 5. 命令行接口草案

```bash
# 通用后处理（万能驱动）：多观测量 + 多输出维度 + 复杂区域
g_gcd_analysis \
  -f run.trr -s run.tpr -n index.ndx \
  -ref Li -sel TFSI,H2O \
  -molmode topology -com mass -split-by moltype \
  -region 'up=slab(z,3,5)' -region 'down=slab(z,-5,-3)' -region 'both=up+down' \
  -out 'dens=density region=both dims=z     nbin=200 low=0 up=8 reduce=avg' \
  -out 'totq=charge  region=both dims=none  reduce=avg' \
  -o profile

# 柱坐标 + 跟随中心（每帧取 PORE 组质心为轴心）
g_gcd_analysis ... \
  -coords cyl -cyl-center-group PORE -cyl-axis z -frame global \
  -region 'pore=cyl(z, 0 0, 1.0) & slab(z, 0, 8)' \
  -out 'rho=charge region=pore dims=r,z nbin=50,100 low=0,0 up=1,8 reduce=none' \
  -o pore

# 局部分子坐标系（每个对象自带原点/朝向）
g_gcd_analysis ... -frame local -coords sph -out 'rdf=rdf dims=r nbin=300 low=0 up=1.5'

# 时间相关
g_gcd_analysis ... -out 'acf=current region=free dims=z reduce=acf corr=current' -o acf

# 粗粒离子液体：阳阴缔合（最近 bead 距离，多壳 CIP/SIP/AGG）+ 寿命 + 团簇
g_gcd_analysis -f run.trr -s run.tpr -n index.ndx \
  -ref CAT -sel ANI -molmode topology \
  -bond-kind contact -bond-metric nearest \
  -bond-cutoff-matrix 'CAT-ANI=0.5' \
  -bond-shell 0,0.35 -bond-shell 0.35,0.7 -bond-network \
  -out 'pair=bond region=both dims=z reduce=avg' \
  -out 'life=bond region=both dims=z reduce=survival bond-persist=1' \
  -out 'clust=bond region=both dims=none reduce=avg bond-network=1' \
  -o association

# 氢键（bond 的特例）
g_gcd_analysis ... -ref WATER -sel WATER -bond-kind hbond \
  -bond-atoms 'O H O' -bond-angle 30 -bond-shell 0,0.25 \
  -out 'hb=bond dims=z reduce=avg' -o hbond

# GCD/CPM 电极数据：运行时落盘（开关） + 分析端读取
mdrun_d -s run -deffnm run -ntmpi 4 -cpmdump edump   # 写 edump.q / edump.phi / ...
g_gcd_electrode -dump edump -s run.tpr -n index.ndx \
  -control itpgcd.bin -out 'ecacf=current dims=none reduce=acf' -o elec
```

通用选项沿用 `gmx_post` 风格：`-b/-e/-dt`（帧范围/步长）、`-CR`（截断）、`-D`（介电常数）等；
分箱/维度写在每条 `-out` 里，未列出的空间轴积分掉。

---

## 6. GCD/CPM 专属数据的输出与分析

**为什么需要**：GCD/CPM 的电极电荷、电流、电极电势、体相电势**不在标准轨迹里**，
只能由 mdrun 在运行时产出。

### 6.1 架构：运行时落盘 + 分析端读取（解耦）

不在 MD 循环里做分箱/累积，而是：

1. **运行时（mdrun）**：由一个**控制开关**决定是否把**原始数据**写到额外文件，
   沿用现有 `out_charge.txt` / `BulkOUT.dat` 的模式（master rank 写、续跑追加、
   步初状态随 `gcd_cpm_restart.dat` 恢复）。
2. **分析端（`g_gcd_electrode`）**：读取这些原始文件 + `tpr`/`index.ndx`，
   复用 `gcd_analysis` 内核（区域、分箱、`acf`/`avg` 等）做分析。

好处：MD 核心改动最小（只写文件，不做分析逻辑）；分析可反复重跑、可换口径，
无需重新模拟；也便于把电极量与非电极量（轨迹里的离子）联合分析。

### 6.2 已有输出

- `out_charge.txt`：每个输出步的**逐电极点电荷**（**记录序**，见 `force.c`
  `ElectrodeQ[rec] = md->chargeA[atom_of_record(rec)]`）。
- `BulkOUT.dat`：体相/正极/负极平均电位，以及（GCD 下）施加电荷与电流。

### 6.3 运行时原始输出：`-cpmdump <prefix>`（已实现）

新增 mdrun 开关 `-cpmdump <prefix>`（空则关闭），在每个电荷求解步由 master rank 把
**逐电极记录的电荷与电位**追加写入 `<prefix>.dump`（自描述二进制）：

```
header:  char magic[8]="GCDDUMP1"; int32 nrec; int32 ncol(=2); int32 recid[nrec]
record:  int64 step; double time(ps); float q[nrec](e); float phi[nrec](V)
```

- 数据源：`Qglob`（逐点电荷）与 `potElectrodeOut`（逐点电位），记录序；`recid` 即
  `UserElectrodeID`（记录 → 原子号），因此分析端无需再读 `itpgcd.bin`。
- 续跑（step>0）只追加记录，不重写 header；fresh run（step 0）截断重建。
- 已实现于 `include/gcd_cpm_dump.h` + `src/mdlib/gcd_cpm_dump.c`，在 `pme.c` 的
  `bCalcQ` 电荷求解之后调用。

验证（`build/cpm_smoke`，20 步）：
- dump 的末条记录电荷与 `out_charge.txt` 末行**逐位一致**；
- `-ntmpi 1` vs `-ntmpi 4` 的 step-0 记录 max |Δq|≈1e-13、|Δφ|=0；
- 5 步 + 续跑 5 步 → 记录 6→12 条、单一 header、step 连续。

### 6.4 体相电势网格：`-cpmdumpgrid <prefix>`（已实现，单 rank）

新增 mdrun 开关 `-cpmdumpgrid <prefix>`（空则关闭），在每个电荷求解步把 PME 电势网格
写入 `<prefix>.grid`（自描述二进制，体积大）：

```
header:  char magic[8]="GCDGRID1"; int32 pnx,pny,pnz; int32 nkx,nky,nkz;
         int32 start_ix,start_iy,start_iz; int32 order; double box[9]
record:  int64 step; double time(ps); float grid[pnx*pny*pnz]
```

- 网格布局同 PME：`grid[(ix*pny+iy)*pnz+iz]`；`nkx/y/z` 是 FFT 网格维度（间距 = box/nk，
  偏移 `order/2-1`），用于把坐标映射到网格索引。单位为内部单位，转伏特乘 `potUnit=0.010364272`。
- 续跑追加；fresh run 重建。
- **DD**：PME 网格是 rank-local；`-ntmpi>1` 时每个 rank 写 `<prefix>.r<rank>.grid`，
  读取器按 header 里的 `start_ix/y/z` 偏移拼接。
- 读取/拼接：`cpm_scripts/gridio.py`（`read_grid` / `phi_z`）、`cpm_scripts/read_grid.py`。
- 验证：`-ntmpi 1/2/4` 的拼接网格与单 rank **一致**（min/max/mean、φ(z) 范围相同）。

逐原子电荷：dump 已含逐记录电荷 + `recid`（记录→原子号），可离线重排为逐原子；无需单独文件。

### 6.5 分析端 `g_gcd_electrode`（已实现）

纯 C 读取器，不依赖 GROMACS 分析库：

```
g_gcd_electrode -dump <prefix> [-o <outprefix>] [-reduce none|acf] [-gk]
                [-bin <axis>:<nbin>:<low>:<up>] [-maxlag N]
```

- 读 `<prefix>.dump`，按 header 里的 `grp`（±1）分成正/负电极。
- 逐记录汇总：总电荷 `Q±(t)`、平均电位 `phi±(t)`；电流 `I± = dQ±/dt`。
- `reduce=none`：输出 `step time Q_pos Q_neg I_pos I_neg phi_pos phi_neg`。
- `reduce=acf`：输出电流自相关 `lag C_pos C_neg C_tot`；加 `-gk` 再输出
  Green–Kubo 累积积分 `intC_pos intC_neg intC_tot`（= Σ C(lag)·dt，电导前因子由用户施加）。
- `-bin axis:nbin:low:up`（axis=x/y/z）：按电极站点位置分 bin，另写
  `<o>.bins.dat`（`coord nsite meanQ meanQpos meanQneg`），即电极表面电荷分布 σ(coord)，
  可与 `g_gcd_analysis` 的离子密度剖面对照。
- 附带 `<outprefix>.dat.meta`。

验证（`build/cpm_smoke`，100 步）：`Q_pos≈−Q_neg≈1.4 e`，`I_pos≈−I_neg`，
故 `C_tot≈0`、`C_pos≈C_neg≈8`，物理自洽。

### 6.6 电极-离子耦合（`cpm_scripts/couple_profiles.py`）

把 `g_gcd_analysis` 的**离子密度剖面**与 `g_gcd_electrode -bin` 的**电极电荷剖面**
在同一坐标上对齐、求相关：

```
g_gcd_analysis ... -out 'dens=density region=all dims=z ...' -o ion
g_gcd_electrode -dump <p> -o elec -bin z:28:0:28
couple_profiles.py ion.dens.dat elec.bins.dat -o couple
```

- 输出 `couple.dat`（`coord ion elec`）与 `couple.phase.dat`（`elec ion`，散点）；
  打印重叠区间的 Pearson 相关系数。
- 验证（MXENE，10 帧）：脚本正确对齐并输出；全局相关≈0（电极电荷只在窄 z 区间非零，
  接口区耦合应看 `couple.dat`/`phase.dat` 或限制坐标范围）。

### 6.7 电势网格 → PMF（`cpm_scripts/pmf_profile.py`）

把电势网格沿面内方向平均得到 φ(z)（×`potUnit`，单位 V），再与离子密度剖面耦合，
给出「离子密度 vs 静电势」与平均力势 `PMF = -kT ln(ρ/ρ_ref)`：

```
g_gcd_analysis ... -out 'dens=density region=all dims=z ...' -o ion   # 离子密度 ρ(z)
mdrun ... -cpmdumpgrid g                                             # 电势网格
pmf_profile.py --grid g ion.dens.dat -o pmf -T 350
```

- 输出 `<o>.dat`：`z(nm) rho(z) phi(z)(V) PMF(kJ/mol)`。
- 网格读取/拼接复用 `gridio.py`（支持 DD）。
- 验证（MXENE，10 帧）：φ(z)∈[−1.84, +2.04] V，PMF 正常输出。

### 6.8 电势网格三维插值 PMF（`g_gcd_couple`）

把电势网格在**每个离子的实际位置**做三维插值（三线性，周期包裹），统计离子数 vs 电势：

```
g_gcd_couple -grid <p> -f run.trr -s run.tpr -n index.ndx -ref electrolyte \
             -o couple -nbin 60 -low -3 -up 3 [-b 0] [-e -1] [-cen 2] [-molmode 0]
```

- 网格→坐标映射：间距 `box/nk`，偏移 `order/2-1`（网格 header 现含 `nkx/nky/nkz`）。
- 输出 `<o>.pmf.dat`（`phi(V) count density`）、`<o>.pot.dat`（`step time mean_phi(V)`）
  与 `<o>.efield.dat`（`step time Ex Ey Ez`，V/nm，离子平均的局域电场 `E=-∇φ`）。
- 复用 `gcd_analysis` 的选分子/质心（`-ref`/`-cen`/`-molmode`）。
- 验证（MXENE，10 帧，1544 离子）：逐帧平均电势 ≈ −0.68 V，直方图总计数 = 离子数×帧数。
- 限制：读单 rank 的 `<prefix>.grid`；DD 需先拼接（`gridio.py`）或用面内平均的
  `pmf_profile.py`。

### 6.9 待确认

- 体相电势网格的体量（是否值得落盘，还是只在需要时开）。
- 输出频率（复用 `OutQfreq`/`freqOut` 还是独立开关）。
- 记录序 → 原子序映射在分析端的读取（`itpgcd.bin` 已有解析代码可复用）。

---

## 7. 分阶段计划

| 阶段 | 内容 | 验收标准 |
|---|---|---|
| **P0 基线** | 选试点（`9g_1Ddensity` + `9g_dipoleACF_cm`），在 openelectrode2 / MXENE 上存档参考输出 | 参考数据入库 |
| **P1 内核** | `gcd_analysis`：拓扑驱动选分子 + 区域布尔组合 + N 维分箱/坐标变换 + 动态分配 + 帧回调 | 单元可编译；区域表达式求值正确 |
| **P2 密度** | `g_gcd_analysis` 驱动 + `density/charge`（单遍多观测量骨架）+ 自描述输出 + `.meta` | 与 `9g_1Ddensity` **逐位一致**；不依赖 `MSD_charge_para.dat` |
| **P3 电极量** | `dipole/current/efield`，对接 GCD/CPM 输出 | 与 `cal_Current`/`cal_DipoleMoment` 一致 |
| **P4 结构** | `rdf/cn/orient/hbond`（含柱/球坐标、平面几何） | 与对应旧工具一致 |
| **P5 能量/力** | LJ+Coul、平均力、电场 | 与 `9g_energy_bin-467` 一致 |
| **P6 时间相关** | `vacf/msd/acf/survival` | 与 `9g_VACF_cm`/`9g_msd_cm` 一致 |
| **P7 电极数据** | 运行时落盘（`-cpmdump`，逐点电荷/电位/电流）+ 分析器 `g_gcd_electrode` + 续跑 | 分析器结果与 `out_charge.txt`/`BulkOUT.dat` 一致；续跑连续 |
| **P8 收尾** | 旧工具标记 deprecated、文档、回归脚本（仿 `phase0_cmp.py`） | 文档 + 回归通过 |

---

## 8. 验收与回归

- **数值一致性**：新工具输出与旧工具在相同输入下逐位/相对误差比对。
- **场景**：`data/test/openelectrode2`（小、恒等映射）、`data/MXENE/initial/1_2V`（大、非恒等）。
- **并行一致性**：在线工具 `-ntmpi 1/4` 的 step-0 结果应逐位一致（延续现有 CPM 验证标准）。
- **性能**：单遍多观测量相对旧“一遍一个”的加速；OpenMP 扩展。

---

## 9. 风险与开放问题

1. **分子粒度兜底**：真实 index 组若含部分分子，`-partial` 策略需实测确认。
2. **区域表达式性能**：每帧每分子求值；需缓存/编译优化，大体系（10k 原子）验证。
3. **坐标系一致性**：柱/球坐标下的几何基元与 bin 边界要统一定义（φ 周期、θ 范围）。
4. **`MSD_charge_para.dat` 兼容**：保留旧路径时如何与新的拓扑路径共存、避免歧义。
5. **在线数据需求清单**：需与 CPM 本体确认最终要输出哪些量、在哪一步、是否影响性能。
6. **偶极参考点**：`-dipole-ref origin|com|interface`，避免净电荷导致的原点依赖。
7. **PBC 展开健壮性**：旧“首原子锚点”对大分子/跨半盒会错，改用 `pbc_dx`。
8. **输出体积**：N 维输出可能很大，需 `-binary`/降采样/分块策略。
9. **跟随中心**（`-cyl-center-group`）：每帧组质心在多 rank/DD 下需正确归约；若组跨 rank 边界，
   需确认质心与区域判定一致。
10. **组合爆炸**：`-region` × `-out` 数量可能很大，需参数校验与输出命名规范，避免误配。
11. **粗粒键判据**：粗粒力场里拓扑键可能不完整或不存在显式键；几何缔合的截断/度量需按你的
    阳阴 bead 定义实测标定（尤其 `nearest` vs `com` 的差异）。

---

## 10. 术语

- **对象**：被分析的最小单位，默认是一个完整分子（其中心用于分箱/配对）。
- **区域**：由几何基元布尔组合得到的空间集合，可有多个命名区域。
- **观测量**：每个对象/原子在每个 bin 里累积的物理量。
- **reduction**：对时间（或滞后）维的处理方式：帧平均、ACF、MSD、存活概率。

---

## 11. 实现进度

### P1 已完成（2026-09-15）

新增文件：
- `include/gcd_analysis.h` — 共享内核 API（对象/区域/坐标/网格）。
- `src/gmxlib/gcd_analysis.c` — 内核实现（编入 `libgmx`）。
- `src/tools/g_gcd_analysis.c` — 万能驱动（编入 `libgmxana`，注册于 `src/tools/CMakeLists.txt`）。

已实现并验证：
| 能力 | 状态 |
|---|---|
| 拓扑驱动选分子（`top.mols`，index 顺序无关） | ✅ |
| 分子粒度 `topology/residue/atoms/atom` + `-partial` 策略 | ✅ |
| 中心 `number/charge/mass/geometry` | ✅ |
| PBC 展开（首原子锚点，正交盒） | ✅ |
| 区域表达式：`slab/box/sphere/cyl/halfspace`，`+ & -`，命名区域引用 | ✅ |
| 笛卡尔 / 柱 / 球坐标变换 | ✅ |
| N 维分箱（1/2/3 维），逐轴 `nbin/low/up` | ✅ |
| 时均 `avg` / 逐帧 `none`（时间轴动态增长） | ✅ |
| 自描述输出 + 同名 `.meta` | ✅ |
| `-b/-e` 帧范围 | ✅ |
| 观测量 `density/charge/mass/count` | ✅ |
| 观测量 `dipole`（分子内 `q(r−r_com)`，三分量） | ✅ |
| 观测量 `current`（`Σ q·v`，三分量，需轨迹含速度） | ✅ |
| 观测量 `cn`（到 `-sel` 的配位数，`-rmin/-rmax`） | ✅ |
| 观测量 `bond`（到 `-sel` 的缔合比例，多壳 CIP/SIP/AGG） | ✅ |
| 多分量输出（`ncomp`，`.dat`/`.meta` 带 component 标签） | ✅ |
| reduction `acf`（自相关 vs lag，逐 cell，输出加 lag 轴） | ✅ |
| reduction `survival`（离子对存活概率 vs lag，逐 cell/壳） | ✅ |
| reduction `msd`（均方位移 vs lag，逐 cell，观测 `pos`） | ✅ |
| 观测量 `rdf`（到 `-sel` 的径向分布 g(r)，可叠加空间维） | ✅ |
| 观测量 `orient`（分子取向角分布 P(angle)，可叠加空间维） | ✅ |
| 观测量 `velocity`（加权速度中心，三分量） | ✅ |
| reduction `vacf`（逐分子速度自相关 vs lag，逐 cell） | ✅ |
| reduction `ngp`（非高斯参数 `<r2> <r4> α2` vs lag，逐 cell，观测 `pos`） | ✅ |
| 观测量 `energy`（到 `-sel` 的 LJ+Coul 分 bin，`-D` 介电常数） | ✅ |
| 观测量 `force`（加权力中心，三分量） | ✅ |
| 观测量 `cluster`（连通分量团簇尺寸分布，`<o>.clusters.dat`） | ✅ |
| 观测量 `sk`（面内偏结构因子 S(k)，`-kmax/-kdim`） | ✅ |
| 观测量 `rdf2d`（二维对分布 g(R,H)，面内径向 + 轴向） | ✅ |
| 观测量 `freevol`（探针格点法的自由体积分数，`-dx/-probe/-ratom`） | ✅ |
| `bond` 角度判据（D–H···A，`-pD/-pH/-pA/-bondangle`，HB 即特例） | ✅ |
| 观测量 `tbond`（拓扑键/约束长度分布，`F_BONDS/F_CONSTR`） | ✅ |
| 观测量 `species`（溶剂化物种：配位组合标签统计，`-selgroups/-cutoff`） | ✅ |
| 逐轴周期开关 `-periodic`（通道/狭缝的受限方向非周期） | ✅ |
| 观测量 `traj` / `distmat`（逐分子中心轨迹 / 逐帧距离矩阵输出） | ✅ |
| 观测量 `localang`（局部分子参考系：分子轴 vs 近邻方向的夹角分布） | ✅ |
| `cn`/`bond` 物种截断矩阵（配置 `cutoff <spA> <spB> <r>`） | ✅ |

验证（MXENE 10V_350K_7，前 3 帧）：
- `-ref CAT` / `-ref ANI` 正确选出 772 个粗粒离子（CAT 为 3 bead，ANI 为 1 bead）。
- 布尔区域：`both=upper+lower`、`upperonly=both-lower` 的电荷分别为全量与半量
  （+602.16 e vs −301.86 e，符号随物种）。
- 柱坐标二维输出 `rho_cyl`：20×140 网格，227 个非零单元。
- `dipole`/`current` 三分量输出正确（`totd`/`totc` 与 z 剖面 `dip`/`cur`）。
- `cn`/`bond`（`-ref CAT -sel ANI -rmax 0.5`）：阳离子配位数 ~2.7，缔合比例 1.0。
- `bond` 多壳（`shell=0:0.35:CIP shell=0.35:0.7:SIP shell=0.7:1.2:AGG`）：每个壳一个分量，
  CIP=0、SIP=1、AGG=1（与配位数一致）。
- `current` 的 `reduce=acf`（400 帧）：总电流 ACF 从 C(0)=30.08 衰减到负值（−3.38），
  符合电流自相关的反散射行为；逐 z-bin 的 ACF 输出为 (lag × z) 二维。
- `bond` 的 `reduce=survival`（400 帧，CIP/SIP 壳）：SIP 存活概率 ≈1（离子液体中离子对在
  1 ps 内基本不解离），输出为 (lag × z × 壳) 多维；无 CIP 对时 S≡0。
- `pos` 的 `reduce=msd`（400 帧）：逐 z-bin 的 MSD 从 0 增长到 ~0.01 nm²（1 ps），
  符合受限离子液体的量级。
- `velocity` 的 `reduce=vacf`（200 帧，CAT）：C(0)≈0.069 (nm/ps)²，量级符合 350 K 热速度
  `3kT/m`，随 lag 衰减；`vacfz` 输出 (lag × z) 二维。
- `pos` 的 `reduce=ngp`（200 帧，CAT）：输出 `<r2> <r4> α2`，短滞后 α2≈0.017（接近高斯）。
- `energy`（CAT-ANI，`-rmax 0.7 -D 1`）：逐 z-bin 的 LJ≈−3~−14、Coul≈−490~−1000 kJ/mol
  （每 CAT），库仑主导，符合离子-离子相互作用；分量为 `LJ`/`Coul`。
- `force`（CAT）：逐 z-bin 的平均力 Fx/Fy/Fz（kJ/mol/nm）。
- `cluster`（CAT+ANI，`-rmax 0.5`）：团簇尺寸分布（并查集连通分量），27 种尺寸、
  最大团簇 664/1544（渗流网络），单体 26、二聚 12。注意 O(N²) 每帧。
- `sk`（CAT-ANI，`-kmax 3 -kdim 2`）：面内偏结构因子；k=0 时 S=Na·Nb，非零 k 有结构；
  输出 `<o>.sk2d.dat`（kx,ky,S）与 `<o>.sk.dat`（径向平均）。MXENE 面内盒子小、k 网格较粗。
- `rdf2d`（CAT-ANI，`r:40:0:1.2 h:28:0:1.4 -kdim 2`）：二维对分布 g(R,H)，峰在
  R≈0.015、H≈0.475 nm（g≈34.5），即轴向接触为主。
- `freevol`（`-ref MXE -dx 0.3`）：探针格点法；框架所在 z 区间分数≈0.4，其余≈1。
- `bond` 角度判据（`-pD 0 -pH 1 -pA 0 -bondangle 120`）：带 D–H···A 角的缔合比例
  ~0.79–1.0（HB 只是 `bond` 的特例，统一判据见 §3.6）。
- `tbond`：拓扑键/约束长度分布（`F_BONDS/F_CONSTR/F_CONSTRNC`）；MXENE 中找到 1 条、
  平均长 0.305 nm（该体系 topol 无 `[bonds]`，故主要来自约束）。
- `species`（`-ref CAT -selgroups ANI -cutoff 0.5`）：按配位组合打标签统计，峰在
  `CAT(ANI)2`/`CAT(ANI)3`（与 CN≈2.7 一致）。
- 逐轴周期（`-periodic 1,1,0`）：z 轴不再最小镜像，z=1 的 CN 由 2.71 变 2.48，
  其余 bin 不变。
- `traj` / `distmat`：分别输出逐分子中心轨迹（`step mol x y z`）与逐帧距离矩阵
  （`step i j distance`）。
- `localang`（`-pA1 0 -pA2 1 -pA3 2 -orient 1 -rmax 0.6`）：分子轴与近邻方向的夹角
  分布 P(local angle)；总和 = 平均近邻数（≈4.3）。
- `rdf`（CAT 周围 ANI）：r<0.37 nm 为 0（排除体积），r≈0.46 nm 处第一配位峰 g≈4.0，
  之后振荡趋近 1；`rdfz` 输出 (r × z) 二维。
- `orient`（CAT，`-pA1 0 -pA2 1 -pA3 2 -orient 1`）：P(angle) 对 36 个角度 bin
  求和为 1.0，呈非均匀分布；`oriz` 输出 (ang × z) 二维。
- 物种截断矩阵（`-ref electrolyte -sel electrolyte`，`cutoff CAT ANI 0.5` 等）：
  `cutoff=0.1` 时 CN=0，按物种对设不同截断时 CN 随之变化，确认矩阵生效。

修复：`survival`/`msd` 的状态数组扩容原用 `sfree`+`snew`（会清空已存数据），已改为
`srenew` + 时间优先布局，扩容只追加、保留已存帧。

修复：同组（`-ref` 与 `-sel` 相同）配对时自配对的排除用了指针比较 `a==b`，而 `ob`/`obsel`
是不同结构体，导致自身未被排除（`cn` 恒 ≥1）。已改为按索引 `i==j` 排除；`rdf` 分支同样
排除了自配对。

编译：`cd build && make g_gcd_analysis -j8` → `build/src/tools/g_gcd_analysis_d`。

配置示例（`gcd_analysis.cfg`）：
```
region upper = slab(z, 14, 28)
region lower = slab(z, 0, 14)
region both  = upper + lower
region pore  = cyl(z, 1.38, 1.862, 1.0) & slab(z, 0, 28)

out dens_both density both avg  z:140:0:28
out rho_cyl   density pore avg  r:20:0:1 z:140:0:28
```

运行：
```
g_gcd_analysis_d -f run.trr -s run.tpr -n index.ndx \
  -ref CAT -cen 2 -coords 1 -center 1.38 1.862 0 \
  -config gcd_analysis.cfg -o out
```

### P0 基线验证（2026-09-15）

旧工具（`gmx_post/`）依赖写死的 `MSD_charge_para.dat`，不易复现；改用 **GROMACS 自带
`g_density`/`g_rdf`** 作为独立参照，在同一轨迹（MXENE 10V_350K_7，前 100 帧）上对照。

脚本：`cpm_scripts/p0_validate.sh` + `cpm_scripts/cmp_xvg.py`。

```
P0_WORK=<workdir> bash cpm_scripts/p0_validate.sh <build> <sysdir> index.ndx ANI ANI 0.495
```

结果：

| 量 | 参照 | 最大绝对差 | 最大相对差 |
|---|---|---|---|
| ANI 数密度 | `g_density -dens number` | 0.0049 (1/nm³) | **0.33%** |
| ANI–ANI RDF（原始索引对齐） | `g_rdf -rdf mol_com` | 0.182 | 1.24 |
| ANI–ANI RDF（插值校正 bin 对齐后） | 同上 | **0.050** | 0.27 |

- 数密度与 `g_density` 逐点吻合到 0.3%，验证了对象选择、分箱与体积归一化。
- RDF 的残差主要来自 **bin 对齐约定**：`g_gcd_analysis`（与 `g_density` 一致）用
  左边缘对齐并输出 bin 中心，`g_rdf` 用中心对齐；插值校正后峰值区残差降到 ~2–3%
  （其余为对尖峰做线性插值的误差）。
- 命令与产物见 `build/post_test/p0_work/`（build 不进仓库）。

### GCD/CPM 运行时落盘 + 分析器（2026-09-15）

- 新增 `-cpmdump <prefix>`：`include/gcd_cpm_dump.h` + `src/mdlib/gcd_cpm_dump.c`，
  在 `pme.c` 的 `bCalcQ` 电荷求解后由 master 写 `<prefix>.dump`
  （header: magic/nrec/ncol/recid/grp/pos；record: step/time/q/phi）。
- 分析器 `g_gcd_electrode`（`src/tools/g_gcd_electrode.c`）：读 dump，按正/负电极分组，
  输出电荷/电流/电位时间序列（`none`）或电流自相关（`acf`）；`-gk` 给 Green–Kubo 积分；
  `-bin axis:nbin:low:up` 给按位置分 bin 的电极电荷分布。
- 读取/比对脚本：`cpm_scripts/read_dump.py`、`cpm_scripts/cmp_dump.py`。
- 验证：dump 电荷与 `out_charge.txt` 逐位一致；单/多 rank step-0 一致；续跑追加正常；
  分析器在 100 步 smoke 上给出自洽的 `Q_pos≈−Q_neg`、`C_tot≈0`。
- 扩展：dump header 增加电极位置；`g_gcd_electrode -bin` 按位置分 bin（表面电荷分布）、
  `-gk` 给 Green–Kubo 电流自相关积分。
- `-cpmdumpgrid <prefix>`：PME 电势网格落盘；单 rank 写 `<prefix>.grid`，DD 写
  `<prefix>.r<rank>.grid`，`cpm_scripts/gridio.py` 拼接读取；`-ntmpi 1/2/4` 结果一致。
- 电极-离子耦合：`cpm_scripts/couple_profiles.py`（剖面相关）、
  `cpm_scripts/pmf_profile.py`（面内平均 φ(z) → PMF）、
  `g_gcd_couple`（网格在离子位置的三维插值 → PMF）。

### 回归测试（`cpm_scripts/regression/`）

自带一个最小 LJ 体系（48 原子 / 16 个三原子分子，含键）与一套覆盖**全部观测量**的配置：

```
bash cpm_scripts/regression/run.sh build          # 比对 golden，打印 PASS/FAIL
REGRESSION_UPDATE=1 bash .../run.sh build          # 刷新 golden
```

- `system/`：`topol.top`/`run.mdp`/`conf.gro`/`index.ndx`/`run.tpr`/`run.trr`（已强制入库，
  绕过根 `.gitignore` 的 `*.tpr/*.trr/*.gro`）。
- `regression.cfg`：27 条 `out`（含 density/…/survival），一次跑完 55 个输出文件。
- `golden/`：55 个基准输出（文本），比对时忽略 `#` 头。
- 验证：`run.sh` 报 `PASS: 55 files match`。

### 待办（后续阶段）
- P0：openelectrode2 / MXENE 的旧工具参考输出存档与逐位对比。
- P2 续：`energy`/`force`/`efield` 观测量；团簇（连通分量）；结构因子；氢键角；
  非高斯/van Hove；自由体积；拓扑键长；非周期轴 / 跟随中心。
- 偶极参考点选项 `-dipole-ref origin|com|interface`；current 的分子总电荷/原子两种口径。
- 非笛卡尔 density 归一化（柱/球 Jacobian）。
- 局部分子参考系、跟随中心（`-cyl-center-group`）。
- 拓扑键（`F_BONDS`）/ 几何缔合判据（§3.6）。
- 电极量深化：`g_gcd_couple` 支持 DD 网格（先拼接）。
  （电极原子冻结，逐原子电极受力无动力学意义，故不做；如需可加"电极整体净力/应力"。）

