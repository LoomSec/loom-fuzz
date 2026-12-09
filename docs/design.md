# `loom-fuzz v0.4` 全局设计：基于 `.lep` 闭环代数的本土有状态强化学习模糊测试系统

> **地位**：`loom-fuzz v0.4` 唯一权威数学与系统设计规范。单进程 Rust 模块职责与执行管线见 [`docs/architecture.md`](architecture.md)，两支柱主网语料采集与单卡 RTX 4090 在线训练规程见 [`docs/training-and-data-plan.md`](training-and-data-plan.md)，项目总览见 [`README.md`](../README.md)。
>
> **代数基座**：本系统直接建立在 `loom-evm v0.21.0` 闭合 `.lep` 关系代数之上，不另建平行的字节码符号执行器、不引入任何文本中间语言、不保留任何旧架构回退分支或按漏洞家族特判的启发式规则。

---

## 1. 第一性原理与旧架构清退账本

### 1.1 第一性原理：从闭合 `.lep` 关系代数原生长出的有状态搜索

在 `loom-evm v0.21.0` 中，单个已分片合约（Sharded Contract）每一次外部调用内部的字节码语义已经由 **Region 关系模型** $R = (\text{Frame}, \text{Guard}, \text{Effects})$ 一次性静态闭合：

- **前向区域内存与存储 SSA（Forward Region-MemorySSA）**：`ep::graph::Graph` 中的 `Region`（`Entry` / `Helper` / `LoopBody`）通过持久化的 `MemoryChain`、`StorageChain`（同时覆盖持久存储与 EIP-1153 瞬态存储）以及跨过程延续投影 `ApplyProjection`（`Stack`、`Guard { outcome, term }`、`FreePointer`、`ReturnData`、`ReturnDataSize`），消解了栈、内存 ABI 切片与循环写族不动点；
- **双向 Nelson-Oppen 归约积（`reason::product::ReducedProduct`）**：在三态已知位域 `TNum`（$\mathcal{T}_{256}$）、区间域 `Interval`（`Range`）、Dow-Sethi-Tarjan 同余闭包 `DstClosure` 与作用域差分约束矩阵 `ScopedZone<u32>`（DBM）四域乘积上执行双向不动点饱和 `saturate()`；
- **五元舍入极性抽象域（`reason::rounding::RoundingDir`）**：在 $O(1)$ 代数时间内将 256 位算术项分类至五元极性格 $\mathcal{R} = \{\text{Exact},\; \text{Floor},\; \text{Ceil},\; \text{Nearest},\; \text{Unknown}\}$；
- **跨过程守卫半环与回调/跨合约代数（`lq::{bdd, wpds, world, cross}`）**：基于加权下推系统（WPDS）计算规范化 `ROBDD` 可达摘要与正常停机后支配关系 `FeasiblePostDom`；通过 `lq::world::{SlotFamily, reentrant_feasible, torn_return}` 判定外部调用切点 $W_p$ 的重入可行性与撕裂返回值差分；通过 `lq::cross` 参数化代入 $\theta_{\text{call}}$ 实现跨合约调用参数与返回值的惰性提升。

既然单次调用内部的控制流、内存布局与局部代数约束已被 `.lep` 静态闭合，**多步与跨合约漏洞合成就绝不是“文本代码生成问题”，也不是“逐指令字节码符号执行问题”**。它在数学上严格收敛为两个在持久化 EVM 状态树上耦合的计算核心：

1. **非交换多步 / 交易内 / 回调裂解态射合成**：前序调用写入的持久存储与瞬态存储非单调地锁定或解锁下游态射的 `ROBDD` 余因子，并在外部调用点展开非交换复合态射 $\Phi^{\text{post}}_c \circ \tau_{\text{cb}} \circ \Phi^{\text{pre}}_c$，要求在 `.lep` 因果读写超图上进行闭环树搜索与长视距信用分配；
2. **非凸 256 位有理曲线与整除截断拐点上的联合前缀连续优化**：跨多步连续参数孔洞 $x_{1..k}$ 存在强耦合（如第 1 步闪电贷与操控规模直接决定第 3 步清算净收益），要求利用 `.lep` 代数边界与舍入拐点在原生 `revm` 上直接执行联合极值求解。

### 1.2 旧架构清退账本（彻底废除的设计及数学根因）

`v0.4` 彻底清退 `v0.1–v0.3` 遗留的全部错误抽象与冗余栈。下表登记的旧机制已在架构上永久废除，严禁以兼容层、配置开关或回退分支形式重新引入：

| 被彻底废除的旧设计 | 数学与系统失效根因 | `v0.4` 本土替代机制 |
| --- | --- | --- |
| **7B 代码大模型（Qwen + LoRA）、Soft-Token 图投影、文本 $\lambda_{\text{EVM}}$ / `lambda_evm.ebnf` / `compact_lep_ir` 与 HTTP `/propose` 通信** | 未开源主网字节码（`0% SigDb`）上自然语言词法先验失效；BPE 线性序列化在置换等变 `.lep` 图上强行注入伪 Token 顺序偏置；350–900 ms/步的 HTTP JSON + 自回归解码延迟将 $10\,\mu\text{s}$ 级原生 `revm` 饿死至 ~5 步/秒。 | 单进程内 ~1.5M 参数商化 `.lep` 超图关系指针-价值 MPNN + 类型化内存 Arena 动作空间（零文本 IR、零进程间通信）。 |
| **无状态开环 GRPO / MRPO 与一切魔法奖励塑形权重（`0.30/0.15`、$\lambda \mathbb{1}_{\text{unlock}}$、人为缩放常数 $\tau_0, \kappa$）** | 丢弃中间世界态 $W_1, W_2$ 将多步有状态规划退化为指数级拒绝采样（全组奖励为 0 导致 $\text{std}(R)=0$ 梯度死锁）；人为混入中间解锁加分或任意价值温度系数必然诱发刷中间分支的奖励黑客（Reward Hacking）。 | 基于持久化 CoW 状态树的闭环 Gumbel-PUCT + 深度 $\ge 2$ 跨态射因果锥 HER + 纯二值损失（$\operatorname{BCE} + D_{\mathrm{KL}}, z \in \{0,1\}$）。 |
| **玩具程序化合成脚手架 `synth_data.py` 与 `1.1 MB/行` 内联文本图 JSONL** | 人工拼装的玩具 Solidity 模板无法覆盖真实主网多代协议的存储别名、代理拓扑与极端舍入边界；每行重复内联导出文本图造成百倍磁盘与解析膨胀。 | 两支柱真实主网分叉语料（复用表示无关的 `manifests/`、`code_cache/`、`fork_cache/` 与 `v0.21.0` `.lep` 二进制分片）。 |
| **双重平行符号执行栈（静态多笔展开器 `cegis/smt.rs` + 93KB 逐字节影子符号 EVM `concolic/{inspector,sym}.rs`）** | `loom-evm v0.21.0` 已在 `.lep` 中闭合分片合约语义；在运行期重复维护逐指令影子栈与字节数组 `QF_ABV` 公式属于三重引擎冗余与性能灾难。 | 以 `.lep` 为唯一符号 IR 的双层执行级联（95% `<20 µs` Tier-0 代数+原生 `revm`；5% Tier-1 具体脊柱惰性 $\theta_{\text{call}}$ `QF_BV`）。 |
| **23 族 `VulnFamily` 按类特判检测器、硬编码选择器（`0xa9059cbb` 等）与分类模板 PoC 生成器（`Erc20Drain`/`L2`/`L3`）** | 逐族堆砌语法启发式既不完备又无法泛化至新协议结构，且违背攻击合成的协议无关性公理。 | 唯一经济守恒判决器 $\varphi_{\text{econ}}$ + 获胜状态树路径 $(W_0 \to W_T)$ 的机械交易与路由轨迹序列化。 |
| **10M 原始 AST Graphormer 与无过滤全量守卫 HER** | 神经网络权重绝不应重复学习 `ReducedProduct` 与 `ROBDD` 已精确判定的 BV256 算术；无过滤 HER 会使 85% 经验回放被单步 `deposit → withdraw` 平庸翻转淹没。 | 50–300 节点的商化效应超图 $\mathcal{H}_{\text{lep}}(s)$ + 严格限定深度 $\ge 2$ 跨态射最小 `UNSAT` 读锥因果过滤的 HER。 |
| **离散 `Bind` 与单步局部 `Optimize` 搜索树动作** | 将数据绑定与数值寻优拆为离散树边会使搜索视距 $H$ 膨胀 3 倍；且单步贪心寻优无法求解“第 1 步头寸决定第 3 步清算”的跨步耦合极值。 | `ReducedProduct::DstClosure` 驱动的类型化观测寄存器池自动合一 + 原生 `revm` 双层联合前缀连续优化反射。 |
| **纯 `GuardId` 位掩码状态去重与无界 $\lfloor \log_2 \rfloor$ 比例分桶** | 纯位掩码会丢弃尚未翻转分支但已改变 `RoundingDir::Floor` 截断斜率的份额膨胀前置态；无界 $\log_2$ 分桶则在单条兑换曲线上引发 $100\times$ 状态爆炸。 | `.lep` 语义商集 $\Sigma_{\text{lep}}(J)$ + 每个活跃整除比值 $r_m$ 的双槽帕累托极值归档 $(\arg\min r_m, \arg\max r_m)$。 |
| **扁平 `transact_commit` 快照、急切跨合约 $\theta_{\text{call}}$ 展开、冻结未分片 `ReturnData` 与含未分片叶的不健全 `UnsatCore` 硬掩码** | 每步提交区块交易会抹除 EIP-1153 `TSTORE` 并回滚未清偿原子闪电贷；急切 $\theta_{\text{call}}$ 在多跳路由上指数爆炸；冻结依赖 $x$ 的未分片调用返回字导致假 `UNSAT`；对含未分片调用的核做硬掩码会因外部隐藏存储写漏报真实路径。 | 三层 CoW 状态树（含交易内 `JournaledState`）+ 具体脊柱惰性 $\theta_{\text{call}}$ + 未分片输入污点二分律 + 100% 闭合分片叶完备掩码定理。 |

---

## 2. 确定性 `.lep` 代数与有状态 Fuzzing + RL 的精确数学边界

系统严格遵守**正交排他公理**：凡可由 `loom-evm v0.21.0` 确定性代数在多项式/微秒级闭合的子问题，一律禁止交由神经网络猜测或随机比特变异；凡属跨步非交换状态组合或 256 位非线性实数极值的子问题，一律禁止强行塞入静态全图展开或 `QF_BV` 位爆破。

| 正交子问题 | 唯一职责所有者 | 精确数学机制（及排他性证明） |
| --- | --- | --- |
| **单次调用内字节码语义、内存/ABI 帧化与循环写族不动点** | **确定性 `.lep`（`loom-evm v0.21.0`）** | 编译期经 `Region` 与 Forward Region-MemorySSA（`MemoryChain`、`StorageChain`、`ApplyProjection`）一次性闭合为有向无环/不动点图。运行期**零**逐 opcode 符号步进。 |
| **世界态条件下的分支可达性、参数域收窄与重入锁反驳** | **确定性 `.lep` 代数（$O(\|\Delta J\|)$）** | 针对实时状态 $J$ 增量偏求值脏存储叶 + WPDS `ROBDD` 余因子约简 + `ReducedProduct::saturate()`（`TNum × Range × DstClosure × ScopedZone<u32>`）+ `lq::world::reentrant_feasible(J_p)`，微秒级完成精确剪枝。 |
| **局部离散前沿守卫求逆（跨合约调用脊柱闭合）** | **确定性 Tier-1 `.lep` `QF_BV`** | 仅在 Tier-0 未命中时，沿真实具体调用脊柱 $\sigma$ 按需惰性应用 `lq::cross` $\theta_{\text{call}}$，将单个目标前沿守卫 $g$ 的残差 `.lep` `Term` DAG 降维至进程内 `QF_BV` 精确求逆。 |
| **非交换多步 / 交易内 / 回调裂解态射合成（$J_0 \to \dots \to J_k$）** | **闭环 Gumbel-PUCT + 商化 `.lep` 超图 MPNN** | 状态写跨 $\|\mathcal{A}\|^H$ 树非单调地锁定/解锁下游 `ROBDD` 与 `torn_return` 撕裂窗口；必须在持久化状态树上通过闭环搜索与 `.lep` 因果超图消息传递完成长视距信用分配。 |
| **非凸 256 位有理曲线（`MulDiv`）与 `Floor`/`Ceil` 截断拐点极值** | **原生 `revm` 双层联合前缀连续优化反射** | 256 位非线性乘除在 `QF_BV` 位爆破下严重退化；利用 `.lep` `ReducedProduct` 区间 + `RoundingDir` 截断拐点种子（$\text{num} = m \cdot \text{den} \pm 1$）+ 原生 `revm` 二进/坐标搜索，在 $\sim 1.2\text{ ms}$ 内求解跨步净收益极大值。 |

---

## 3. 三层写时复制 (CoW) EVM 状态树 $\mathcal{T}$ 与 `.lep` 帕累托状态商集

### 3.1 三层写时复制 EVM 状态层级

模糊测试与强化学习统一运行在一棵持久化写时复制（Copy-on-Write）EVM 状态树 $\mathcal{T}$ 上，精确对应以太坊虚拟机的三个物理执行粒度：

1. **Level 1 — 跨交易世界态 $W_t$（Inter-Transaction World）**：
   已封账提交的区块与账户状态（由 `CommitTx` 生成，起始根为目标区块前态快照 $W_0$）。跨区块环境推进算子 `Warp(\Delta t)` 与 `Roll(\Delta b)` **严格受控激活**：当且仅当当前活跃态射的 `ROBDD` 支撑集中显式包含 `.lep` 环境输入叶 `Term::Env`（对应 `InputKind::{Timestamp, Number}`）时才暴露受守卫区间约束的时间/区块步进，彻底杜绝无时间依赖协议上的无效环境分支。
2. **Level 2 — 交易内日志检查点 $J_{t,i}$（Intra-Transaction `revm::JournaledState` Checkpoint）**：
   在一笔尚未闭合的攻击者路由（Router）原子交易内部，以 $O(1)$ CoW 方式派生 `revm::JournaledState` 检查点 $J_{t,0} \to J_{t,1} \to \dots \to J_{t,i}$。该层原生保留单笔原子交易内的**多步未清偿闪电贷上下文**与 **EIP-1153 瞬态存储（`TSTORE`/`TLOAD`）**，从根源消除“每步强制提交区块交易导致 `TSTORE` 被清空及闪电贷提前回滚”的建模错误。
3. **Level 3 — 代数回调裂解态 $(J_p, \Phi^{\text{post}}_c)$（Algebraic Callback Splice）**：
   在 `.lep` 外部调用节点 $c$（`NodeOp::Effect { kind, args, call_instance, world }`）处，设外层态射前半段 $\Phi^{\text{pre}}_c$ 执行至调用发出瞬间的半提交检查点为 $J_p$。当 `lq::world::reentrant_feasible(J_p)` 判定可满足（并由 `lq::world::torn_return` 标记潜在跨合约只读撕裂窗口）时，状态树在该切点挂起外层后半段延续 $\Phi^{\text{post}}_c$，允许子态射序列 $\tau_{\text{cb}}$ 在 $(J_p, \Phi^{\text{post}}_c)$ 上执行并随后无缝闭合复合态射 $\Phi^{\text{post}}_c \circ \tau_{\text{cb}} \circ \Phi^{\text{pre}}_c$。

```text
Level 1 (跨交易已提交世界)     W_0 ──────────────────────────► W_1 ── (按需 ROBDD Term::Env 激活 Warp/Roll)
                                │                               ▲
                                ▼ (开启 Router 原子交易)         │ CommitTx (须清偿且非 Revert)
Level 2 (交易内 JournaledState) J_{0,0} ── Step ──► J_{0,1} ────┴── Step ──► J_{0,2} (保留 TSTORE / 闪电贷)
                                                      │
                                                      ▼ Φ^pre_c (reentrant_feasible(J_p) == SAT)
Level 3 (代数回调裂解上下文)                   (J_p, Φ^post_c) ── τ_cb ──► (J'_p, Φ^post_c) ── Φ^post_c ──► J_{0,2}
```

### 3.2 `.lep` 语义状态商集 $\Sigma_{\text{lep}}(J)$ 与双槽帕累托极值归档

为同时避免“纯分支位掩码丢弃数值通胀前置态”与“无界对数分桶引发状态空间爆炸”，状态树 $\mathcal{T}$ 将任意检查点 $J$ 投影至 `.lep` 语义等价键：

$$\Sigma_{\text{lep}}(J) \;=\; \Big(\operatorname{ROBDD\_cofactor\_mask}(J),\; \operatorname{div\_sign\_regime}(J)\Big)$$

- **$\operatorname{ROBDD\_cofactor\_mask}(J)$**：将 $J$ 的实时持久存储与瞬态存储代入 Bundle 内全部 `Region` 的 WPDS `ROBDD` 摘要（结合 `FeasiblePostDom` 正常返回可达性）后得到的余因子特征位向量；
- **$\operatorname{div\_sign\_regime}(J)$**：对每个读取实时存储且舍入极性满足 `RoundingDir ∈ {Floor, Ceil}` 的活跃 `.lep` 除法节点 $m$（`Term::Binary { op: Div | SDiv, left: num_m, right: den_m }`），将其当前分子分母量级关系划分为四元离散机制：
  $$\operatorname{regime}_m(J) \;\in\; \big\{\texttt{Zero}\; (\text{num}_m = 0),\;\; \texttt{<1}\; (0 < \text{num}_m < \text{den}_m),\;\; \texttt{==1}\; (\text{num}_m = \text{den}_m),\;\; \texttt{>1}\; (\text{num}_m > \text{den}_m)\big\}.$$

**双槽帕累托极值归档律（2-Slot Pareto-Extremal Archive）**：在同一个离散商等价类 $\Sigma_{\text{lep}}$ 内部，对每一个活跃整除比值 $r_m(J) = \text{num}_m(J) / \text{den}_m(J)$，语料库**至多保留两个帕累托极值状态槽位**：

$$\mathcal{P}_{\Sigma}(m) \;=\; \Big(\arg\min_{J \in [\Sigma]} r_m(J),\;\; \arg\max_{J \in [\Sigma]} r_m(J)\Big)$$

只有严格刷新某个活跃 $r_m$ 极小值或极大值的同商状态才更新对应槽位。该设计以严格有界的 $O(M_{\text{div}})$ 容量，完备保留了金库份额通胀（Share Inflation）与池储备偏斜（Reserve Skew）在跨越整除截断阈值前后的全部极端状态。

---

## 4. 类型化内存态射动作空间 $\mathcal{A}(s)$（零文本 IR）

在任意状态 $s = J_{t,i}$（或裂解态 $(J_p, \Phi^{\text{post}}_c)$），强化学习与树搜索的合法离散动作集 $\mathcal{A}(s)$ 直接由进程内 `.lep` 强类型 Arena 索引构成，**不存在任何字符串语法树、EBNF 解码器或文本序列化层**：

1. **`Step(ContractId, RegionId, ChainId)`**：
   在当前交易内检查点 $J_{t,i}$ 上调用分片合约 `ContractId` 的入口/区域态射 `(RegionId, ChainId)`。启用条件为该 `ChainId` 对应的 `ROBDD` 余因子在 $J_{t,i}$ 下非恒假（或拥有单步可达的前沿守卫原子）。
2. **`Splice(ContractId, CallInstanceId, \tau_{cb})`**：
   对包含外部调用实例 `CallInstanceId` 且满足 `lq::world::reentrant_feasible(J_p)` 可满足的外层态射，执行前半段 $\Phi^{\text{pre}}_c$ 至切点 $J_p$，切入受控回调子态射 $\tau_{\text{cb}}$，返回后恢复执行 $\Phi^{\text{post}}_c$。
3. **`CommitTx`**：
   闭合当前攻击者 Router 帧并将 `JournaledState` $J_{t,i}$ 封账提交为下一跨交易世界态 $W_{t+1}$（当且仅当当前 Router 帧具备偿付能力且非 Revert 停机时启用；若活跃 `ROBDD` 引用环境叶 `Term::Env`，则附带代数定界的 `Warp` / `Roll`）。

**从离散动作空间中确定性剥离的两类伪离散操作**：

- **类型化观测寄存器池（Typed Observation Register Pool）**：每个状态节点维护前序步骤产生的 `ReturnData` 字、已观测 `Storage` 字与拓扑地址集合。在执行动作时，`ReducedProduct::DstClosure` 同余闭包自动将目标态射 `Calldata` 参数孔洞与同余类中的观测寄存器做**确定性代数合一**，无需离散 `Bind` 动作。
- **连续数值孔洞定长**：所有自由 `uint256` / `int256` 金额、滑点与头寸参数均由 Tier-0/Tier-1 可行域与 §5.3 双层联合前缀连续优化反射在原生 `revm` 中自动闭合，无需离散 `Optimize` 动作。

---

## 5. 双层符号-具体级联执行与双层联合前缀连续优化反射

每一次状态树转移 $(s, a)$ 均经由单一进程内 Rust 执行管线完成，将代数传播、按需 SMT 与连续极值搜索紧密咬合：

### 5.1 Tier-0 微秒级代数快路径（覆盖 ~95% 搜索边，`<20 µs`）

1. **脏槽倒排增量传播**：加载 Bundle 时预构建 `SlotFamily -> [GuardId, DivId]` 倒排索引。对于父子状态存储差分 $\Delta J$，仅在 $O(|\Delta J|)$ 时间内增量更新脏 `(addr, SlotFamily)` 关联的守卫与除法项。
2. **`ReducedProduct` 不动点饱和**：在目标态射守卫链上运行 `ReducedProduct::saturate()`（`TNum × Interval(Range) × DstClosure × ScopedZone<u32>(DBM)`），导出闭合参数可行域 $\Pi(J) = \prod_j (\text{TNum}_j, \text{Range}_j, \text{DBM})$；若饱和判定 `is_unsat()`，立即以微秒级零求解器开销证伪返回。
3. **代数极值与截断拐点种子生成**：从 $\Pi(J)$ 确定性抽取紧致种子集——包括 `DstClosure` 寄存器等式绑定、五元 `RoundingDir` 整除截断拐点（$\text{num} \in \{0,\; 1,\; \text{den}-1,\; \text{den},\; \text{den}+1\}$ 及整数倍邻域 $m \cdot \text{den} \pm 1$）以及 `Range` 上下极值端点。
4. **轻量边界记录原生执行**：在原生 `revm` 中挂载轻量级 **`CallBoundaryRecorder`**（**仅**挂载 `call`、`call_end`、`sload` 三个边界钩子，**零**逐 opcode 拦截、零影子栈），执行种子以获得子检查点 $J'$ 与真实**具体调用脊柱（Concrete Call Spine）** $\sigma$。

### 5.2 Tier-1 按需具体脊柱惰性 $\theta_{\text{call}}$ `QF_BV` 与未分片输入污点二分律（~5% 搜索边）

**仅当** Tier-0 未能满足目标态射支撑集中的前沿 `.lep` 守卫 $g \in \operatorname{supp}(a)$ 时，按需触发 Tier-1 局部求逆：

1. **已分片被调合约（Sharded Callees）——具体脊柱惰性 $\theta_{\text{call}}$ 提升**：
   严格沿着 Tier-0 `CallBoundaryRecorder` 记录的具体调用脊柱 $\sigma$，按需惰性调用 `lq::cross` 的参数化代入算子 $\theta_{\text{call}}$（将调用点实参映射至被调方 `caller`、`address(this)`、`callvalue`、`calldata[4 + 32k]` 及 `DELEGATECALL` 库存储上下文），把被调合约正常停机出口 `Halt { Return, data }` 的 `.lep` `Term` DAG 内联代入 $g$ 中未解析的 `Term::ReturnData { call }` 叶子，随后仅将残差位向量 DAG 下沉至进程内 `QF_BV` 求解器。**严禁**在静态调用图上做急切多跳展开。
2. **未分片外部被调合约（Unsharded External Callees：Vyper / `via-IR` / 手写内联汇编）——输入污点二分律（Input-Taint Split Law）**：
   对落入未分片外部合约 $C_{\text{ext}}$ 的调用节点 `NodeOp::Effect { kind: Call | Staticcall, args, .. }`，检查实参项 `args` 在 `.lep` 中的输入污点锥：
   - **无 $x$ 污点（Untainted）**：若 `args` 对自由交易输入孔洞 $x$ 零依赖，则该调用在状态 $J$ 下的返回行为完全确定，直接将 `Term::ReturnData { call }` 精确接地为 `CallBoundaryRecorder` 在 $J$ 上记录的具体返回字；
   - **有 $x$ 污点（$x$-Tainted）**：若 `args` 依赖自由输入 $x$，在 `QF_BV` 中将 `Term::ReturnData { call }` 保留为**存在量词自由位向量 $r_{\text{call}} \in \text{BV}_{256}$**（从根本上消除冻结返回值造成的**假 UNSAT**）。若 `QF_BV` 产出候选模型 $(x^*, r^*_{\text{call}})$，立即在可行域 $\Pi(J)$ 上通过原生 `revm` 执行割线法 / 零阶残差收敛：
     $$\big|C_{\text{ext}}(J,\, f(x)) - r^*_{\text{call}}\big| \;\longrightarrow\; 0$$
     且**当且仅当**候选输入在原生 `revm` 中具体执行确认满足 $g$ 时才接纳子状态 $J'$（**零假 UNSAT、零伪 SAT、零字节码影子符号 EVM**）。

### 5.3 双层联合前缀连续优化反射（Bilevel Joint Prefix Continuous Optimization Reflex）

每当动作前缀 $\vec{a}_{1..k}$ 触及任何涉及价值划转、代币余额变动或储备核算的 `.lep` 效应时，系统不在单步上做短视贪心定长，而是对整条前缀的全部连续参数孔洞 $x_{1..k} \in \gamma(\Pi_{1..k})$ 触发联合双层极值反射：

$$\max_{x_{1..k} \in \gamma(\Pi_{1..k})} \Delta\mathcal{V}_{\text{net}}\!\Big(\vec{a}_{1..k}(x_{1..k});\; W_0\Big)$$

该反射器直接利用 `.lep` 守卫节点的精确区间边界、比较与算术有符号性（`SLt` / `SDiv` vs. `Lt` / `Div`）以及 `RoundingDir` 截断拐点坐标进行初始化，在原生 `revm` 上执行**尺度不变二进网格（Scale-Invariant Dyadic Grid）+ 坐标交替精化**。典型 64 次原生 `revm` 求值仅需 **$\approx 1.2\text{ ms}$**，即可精确对齐跨步闪电贷本金、价格冲击极值点与截断套利阈值。

---

## 6. 本土单进程强化学习内核

### 6.1 静态/动态分离的商化 `.lep` 效应超图 $\mathcal{H}_{\text{lep}}(s)$ 与 ~1.5M 指针-价值 MPNN

神经网络绝不消费原始字节码、BPE 文本或底层算术 AST，而是直接作用在经 `.lep` 代数商化后的紧致**效应超图 $\mathcal{H}_{\text{lep}}(s)$** 上：

- **四类强类型商节点（每个多合约 Bundle 仅 50–300 个节点）**：
  1. `RegionMorphism`：可调用或可裂解的 `(ContractId, RegionId, ChainId)` 态射节点；
  2. `SlotFamily`：`lq::world::SlotFamily`（`Scalar`、`FixedArray`、`Hashed { root, depth, field_off }`）规范化持久/瞬态存储家族节点；
  3. `CallSite`：携带 `call_instance` 身份及 `reentrant_feasible` / `torn_return` 代数标记的跨合约与回调切点节点；
  4. `FrontierGuard`：支配未解锁效应或经济出口的规范化 `ROBDD` 前沿守卫节点。
- **单次编译静态嵌入 $E_{\text{static}}$**：在加载 Bundle 时**仅计算一次**，编码跨合约调用拓扑、`SlotFamily` 读写超边、`reentrant_feasible` / `torn_return` 裂解关系、五元 `RoundingDir` 极性 $\mathcal{R}$ 以及静态 `ReducedProduct` 不变量。
- **微秒级脏槽增量动态头（单进程内 `<50 µs`–`0.15 ms`）**：每步状态转移仅对脏 `SlotFamily` 数值变化、实时 `ROBDD` 余因子位、`div_sign_regime` 与双槽帕累托比值增量、挂起的 $\Phi^{\text{post}}_c$ 回调延续上下文以及活跃 `UnsatCore` 标记做局部增量更新，由 **~1.5M 参数的关系消息传递指针-价值网络（Relational Pointer-Value MPNN）** 直接输出动态动作集的指针 Logits 与价值概率：
  $$f_\theta\!\big(\mathcal{H}_{\text{lep}}(s),\; g\big) \;\longmapsto\; \Big(\ell_\theta(a \mid s, g),\;\; V_\theta(s, g) \in (0, 1)\Big), \qquad a \in \mathcal{A}(s).$$

### 6.2 Day-0 零参数最短因果跳距先验

策略对数先验严格定义为实时 `.lep` 因果超图上的无参数结构距离先验与神经网络残差之和：

$$\log P(a \mid s, g) \;=\; -d_{\mathcal{H}_{\text{lep}}(s)}(a, g) \;+\; \ell_\theta(a \mid s, g), \qquad \ell_{\theta_0} \;\equiv\; 0$$

其中 $d_{\mathcal{H}_{\text{lep}}(s)}(a, g) \in \mathbb{N}$ 是实时超图 $\mathcal{H}_{\text{lep}}(s)$ 上从态射 $a$ 的写/调用效应通往目标 $g$ 未满足读锥的无权最短因果跳距。在初始零权重 $\ell_{\theta_0} \equiv 0$（**Day-0**）下，无需任何预训练 checkpoint 或手工特征权重，系统即天然按精确跨合约存储因果链引导搜索。

### 6.3 闭环 Gumbel-PUCT 搜索与完备跨合约 UNSAT 兄弟掩码定理

在线漏洞搜索以 $g = \varphi_{\text{econ}}$ 为条件，在 CoW 状态树 $\mathcal{T}$ 上执行 **Gumbel-Top-$k$ 顺序折半（Sequential Halving）PUCT 搜索**（每步仿真预算 $N = 16\text{–}32$），在小样本预算下保证改进策略 $\pi_{\text{Gumbel}}(\cdot \mid s, g)$ 的单调价值提升，并由如下完备代数掩码定理实时剪除死子树：

> **定理（完备跨合约 UNSAT 兄弟掩码定理）**：
> 设在状态 $s$ 下尝试态射 $a$ 返回不可满足证明 `UNSAT`，且经 $\theta_{\text{call}}$ 跨合约提升后的最小不可满足核读锥为 $U$。**当且仅当** $U$ 的全部状态叶 **100% 由闭合的已分片 `(ContractId, SlotFamily)` 叶子构成**（即 $U$ 中含有**零**个来自未分片外部合约的存在量词自由返回字 $r_{\text{call}}$）时，状态 $s$ 下一切满足写集不相交条件
> $$\operatorname{Writes}(a') \cap U \;=\; \emptyset$$
> 的兄弟态射 $a' \in \mathcal{A}(s)$ 在解锁 $U$ 上可证代数无效，予以**硬掩码（Hard-Masked）**直至后续路径写入 $U$ 中的至少一个 `(ContractId, SlotFamily)`。
>
> *完备性边界*：若 $U$ 中包含任何未分片外部调用叶，由于未分片合约的内部存储写不在 `.lep` 静态写集 $\operatorname{Writes}(a')$ 的可见闭包内，系统严格禁止对该核施加兄弟硬掩码，从而保证 **100% 零假剪枝（Zero Unsound Pruning）**。

### 6.4 零魔法权重二值损失与深度 $\ge 2$ 跨态射因果锥 HER

`f_\theta` 的训练彻底摒弃一切标量奖励混合系数，仅消费两类纯粹二值可验证轨迹（$z \in \{0, 1\}$）：

1. **真实经济突破轨迹集 $\mathcal{D}_{\text{econ}}$**：满足 $\Delta\mathcal{V}_{\text{net}}(W_0 \to W_T) - C_{\text{gas}} > 0$ 的轨迹，直接标注为主目标正例 $(g = \varphi_{\text{econ}}, z = 1)$；
2. **深度 $\ge 2$ 跨态射因果锥事后经验回放集 $\mathcal{D}_{\text{HER}(d \ge 2)}$**：若搜索轨迹在深度 $k \ge 2$ 处首次翻转某个前沿守卫 $g^*$，且同时满足：
   - **深度-1 不可满足性**：从初始世界态 $W_0$ 出发在深度 1 处，$g^*$ 经代数/SMT 判定为**可证 `UNSAT`**，其最小不可满足读锥为 $U(g^*, W_0)$；
   - **跨态射因果写入**：前缀轨迹 $\tau_{1..k-1}$ 真实写入了 $U(g^*, W_0)$ 中的**至少一个 `(ContractId, SlotFamily)`**；
   则将该多步因果解锁轨迹事后重标定为 $(g = g^*, z = 1)$。一切单步即可满足的平庸业务分支（如常规存取款或授权）被 100% 代数剔除。

网络参数 $\theta$ 统一最小化纯二值交叉熵与 Gumbel 改进策略的 KL 散度（**零魔法奖励权重、零人工温度系数**）：

$$\mathcal{L}(\theta) \;=\; \mathbb{E}_{(s,\, g,\, \pi_{\text{Gumbel}},\, z) \sim \mathcal{D}_{\text{econ}} \cup \mathcal{D}_{\text{HER}(d \ge 2)}} \Big[\, \operatorname{BCE}\!\big(V_\theta(s, g),\, z\big) \;+\; D_{\mathrm{KL}}\!\big(\pi_{\text{Gumbel}}(\cdot \mid s, g) \,\big\|\, \pi_\theta(\cdot \mid s, g)\big) \,\Big], \qquad z \in \{0, 1\}.$$

---

## 7. 唯一经济守恒判决器 $\varphi_{\text{econ}}$、机械 PoC 序列化与单进程边界

### 7.1 唯一漏洞定罪判据 $\varphi_{\text{econ}}$

系统不存在任何按漏洞名称分类的二级裁判。全系统唯一的漏洞定罪充要条件 $\varphi_{\text{econ}}$ 为：在真实原生 `revm` 中，存在一条从初始分叉世界态 $W_0$ 到已提交终态 $W_T$ 的非回滚（Non-Reverting）具体交易序列，使得攻击者受控联盟（外部账户 EOA 与受控 Router / Callback 合约）的**链上清算锚定净价值**严格增长：

$$\varphi_{\text{econ}}(W_0 \to W_T) \;\Longleftrightarrow\; \Delta\mathcal{V}_{\text{net}}(W_0 \to W_T) - C_{\text{gas}} \;>\; 0$$

- **清算锚定计价**：所有非基准代币持仓必须按分叉快照上具有真实对手盘深度的链上流动性池可执行清算净值折算为基准计价资产（ETH / WETH 及主网主流稳定币），攻击者自铸或无真实流动性的代币清算价值恒为 $0$；
- **原子偿付闭合**：一切闪电贷与交易内借贷均须在 `CommitTx` 封账前本息结清（否则 `revm` 整笔交易回滚，无法生成合法终态 $W_T$），从构造上保证 **`0%` 伪阳性（`sat_spurious = 0`）**。

### 7.2 机械交易轨迹 PoC 序列化

一旦状态树发现满足 $\varphi_{\text{econ}}(W_0 \to W_T)$ 的已提交叶节点 $W_T$，PoC 生成器直接沿树父指针回溯路径 $W_0 \to \dots \to W_T$，将已验证的具体提交交易列表、攻击者 Router 批量调用 calldata、区块环境步进（若有）以及回调裂解切点 $\tau_{\text{cb}}$ 的具体字节级分派表**机械序列化**为确定性离线重放包与 Foundry `forge test` 用例——**零漏洞家族模板、零启发式代码拼装**。

### 7.3 单一 Rust 二进制进程边界

`loom-fuzz v0.4` 的整个运行期搜索与在线自博弈闭环严格封装于**单一原生 Rust 二进制进程**之内（详见 [`docs/architecture.md`](architecture.md)）：

- **代数与 `.lep` 内核**：直接链接 `loom-evm v0.21.0`（`ep::Graph`、`MemoryChain` / `StorageChain` / `ApplyProjection`、`ReducedProduct`、`RoundingDir`、WPDS `ROBDD` + `FeasiblePostDom`、`lq::world::{SlotFamily, reentrant_feasible, torn_return}`、`lq::cross` $\theta_{\text{call}}$、`ep::eval`）；
- **状态树与执行引擎**：三层 CoW `revm` 状态树 $\mathcal{T}$、轻量 `CallBoundaryRecorder`、双层联合前缀连续优化器与进程内按需 `QF_BV` 求解器；
- **本土强化学习内核**：进程内 ~1.5M 商化 `.lep` 超图 MPNN 增量张量推理、Gumbel-PUCT 搜索器与深度 $\ge 2$ 因果锥 HER 回放缓冲区（两支柱主网离线语料与单卡 RTX 4090 训练流水线见 [`docs/training-and-data-plan.md`](training-and-data-plan.md)）。

模糊测试热循环内**零 Python 守护进程、零 HTTP/JSON IPC、零字节码影子 EVM、零旧版兼容回退代码**。
