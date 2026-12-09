# `loom-fuzz` 系统架构概览（`v0.4` 本土 `.lep` 有状态强化学习模糊测试系统）

`loom-fuzz v0.4` 是直接构建在 **[loom-evm](https://github.com/LoomSec/loom-evm) `v0.21.0`**（前向区域内存 SSA / Forward Region-MemorySSA 闭合 `.lep` 进程内代数库）之上的**单进程本土 `.lep` 有状态强化学习（Stateful RL）EVM 漏洞模糊测试与 Foundry PoC 合成系统**。

全系统运行于**单一 Rust 二进制进程边界**内：以 `loom-evm v0.21.0` 闭合关系代数作为**唯一符号中间表示（Sole Symbolic IR）**，结合三层写时复制（CoW）`revm 42` 状态树、微秒级双层符号-具体级联执行、双层联合前缀连续优化反射、进程内 ~1.5M 参数商化 `.lep` 超图指针-价值 MPNN + 闭环 Gumbel-PUCT + 深度 $\ge 2$ 因果锥事后经验重标定（HER），以及唯一清算锚定经济守恒判决器 $\varphi_{\text{econ}}$。搜索闭环内**零外部 Python 守护进程、零 HTTP JSON 进程间通信、零文本 IR 序列化解码、零字节码级影子符号 EVM、零按漏洞族硬编码规则模板、零魔法奖励权重**。

完整数学形式化推导、定理边界与数据结构规范详见 **[`docs/design.md`](design.md)**；双机归档采集与单卡 RTX 4090 在线强化学习训练运行手册详见 **[`docs/training-and-data-plan.md`](training-and-data-plan.md)**。

---

## 1. 确定性 `.lep` 代数与有状态 Fuzzing + RL 的正交分工

`loom-fuzz v0.4` 严格遵循“确定性代数已闭合的子问题绝不交给神经网络重复近似，非线性跨步组合问题绝不暴力展开进单次 SMT”的正交边界：

| 子问题 | 归属层 | 数学机制与性能量级 |
|---|---|---|
| 单次调用内字节码语义、内存/ABI 切片与循环写族 | **`loom-evm v0.21.0` `.lep` 静态编译** | 前向区域内存 SSA（`Region`、`MemoryChain`、`StorageChain`、`ApplyProjection`）一次性闭合，运行期零逐指令符号解释。 |
| 状态条件化分支可行性、参数域收窄与重入锁反驳 | **确定性 `.lep` 增量代数（$O(\|\Delta J\|)$）** | 针对活跃状态 $J$ 的局部求值、增量 `ROBDD` 余子式化简、`ReducedProduct`（`TNum × Interval × DstClosure × ScopedZone(DBM)`）饱和与 `lq::world::reentrant_feasible(J_p)`，微秒级完成。 |
| 局部离散前沿守卫（Frontier Guard）求逆 | **按需 Tier-1 脊柱惰性 `.lep` `QF_BV`** | 仅沿具体调用脊柱通过 `lq::cross` $\theta_{\text{call}}$ 惰性复合目标前沿守卫 $g$ 的残差 `.lep` `Term` DAG，交由进程内 `QF_BV` 求解（仅占 ~5% 树边）。 |
| 非交换跨步 / 交易内多调用 / 回调态射组合（$J_0 \to \dots \to J_k$） | **闭环 Gumbel-PUCT + 商化 `.lep` 超图 MPNN** | 状态写入非单调地锁死或解锁下游 `ROBDD`，需要在商化 `.lep` 因果读写超图上进行闭环树搜索与长视距信用分配。 |
| 非凸 256 位有理数曲线（`MulDiv`）与 `Floor`/`Ceil` 截断拐点极值 | **原生 `revm` 双层联合前缀连续优化反射** | 避开 256 位非线性乘除的 `QF_BV` 位爆破瓶颈；利用 `.lep` 区间边界与 `RoundingDir` 拐点种子在原生 `revm` 中经 ~64 次求值（$\approx 1.2\text{ ms}$）联合最大化净提取价值。 |

---

## 2. 单进程端到端五大核心子系统

### 2.1 进程内 `.lep` 拓扑闭合与静态效应超图编译

1. **链上协议簇自动拓扑闭合**：从目标合约与锚定区块 $B-1$ 出发，自动解析 `EIP-1167` 最小代理、`EIP-1967` / OpenZeppelin 透明与 UUPS 代理、Beacon 代理、`EIP-2535` Diamond 切面，以及存储槽地址引用与静态/动态调用关联协议，按运行时 `codehash` 去重并在进程内加载/编译为 `loom-evm v0.21.0` `.lep` 分片。
2. **商化 `.lep` 效应超图（$\mathcal{H}_{\text{lep}}$）与单次静态嵌入（$E_{\text{static}}$）**：
   - 将多合约 `.lep` 投影为紧凑的四类强类型节点超图（每个协议簇仅 50–300 个节点，而非原始指令 AST）：`RegionMorphism`（可执行区域态射）、`SlotFamily`（存储布局家族）、`CallSite`（外部调用与回调切点）、`FrontierGuard`（前沿分支守卫）。
   - 在协议簇加载时**一次性编译**静态嵌入 $E_{\text{static}}$，完整编码跨合约调用拓扑、`SlotFamily` 读写因果超边、`lq::world::{reentrant_feasible, torn_return}` 重入与撕裂返回结构、5 元舍入极性域 `RoundingDir` $\mathcal{R}$、WPDS `ROBDD` + `FeasiblePostDom` 支配关系以及静态 `ReducedProduct` 不变量。

### 2.2 三层 CoW `revm 42` 状态树 $\mathcal{T}$、帕累托商集 $\Sigma_{\text{lep}}(J)$ 与类型化态射动作

模糊测试在持久化三层写时复制（CoW）EVM 状态树 $\mathcal{T}$ 上推进，精确覆盖真实链上多交易与原子闪电贷/瞬态存储语义：

1. **三层精确 EVM 状态层级**：
   - **Level 1 — 跨交易提交世界 $W_t$**：区块与已提交交易状态（`CommitTx`；`Warp(\Delta t)` / `Roll(\Delta b)` 严格仅在活跃 `ROBDD` 中出现 `.lep` `Term::Env{Timestamp|Number}` 叶子时按需激活）。
   - **Level 2 — 交易内日志检查点 $J_{t,i}$**：未闭合攻击者路由交易内的 $O(1)$ `revm::JournaledState` 快照，原生保留多步原子闪电贷上下文与 **EIP-1153 `TSTORE`/`TLOAD` 瞬态存储**，避免逐调用强行提交导致的瞬态存储清零或未还款闪电贷回滚。
   - **Level 3 — 代数回调裂解点 $(J_p, \Phi^{\text{post}}_c)$**：在满足 `lq::world::reentrant_feasible(J_p)` 的外部调用实例 `c` 处，展开原子复合态射 $\Phi^{\text{post}}_c \circ \tau_{\text{cb}} \circ \Phi^{\text{pre}}_c$，并将挂起的后继延续 $\Phi^{\text{post}}_c$ 显式作为策略决策条件。
2. **`.lep` 语义状态商集与双槽帕累托极值归档（$\Sigma_{\text{lep}}(J)$）**：
   每个状态 $J$ 映射至代数等价键：
   $$\Sigma_{\text{lep}}(J) = \big(\text{ROBDD\_cofactor\_mask}(J),\; \text{div\_sign\_regime}(J)\big)$$
   其中 `div_sign\_regime(J)` 将每个读取活跃存储且 `RoundingDir ∈ {Floor, Ceil}` 的 `.lep` `Term::Binary{op: Div}` 划分为 `{Zero, <1, ==1, >1}` 四个符号区间。在同一等价类 $\Sigma_{\text{lep}}$ 内，语料库对每个活跃除法比率 $r_m = \text{num}_m / \text{den}_m$ 最多保留**双槽帕累托极值状态** $(\arg\min_J r_m(J), \arg\max_J r_m(J))$，在彻底消除无界 $\lfloor \log_2 \rfloor$ 分桶爆炸的同时，无损保留份额通胀（Share Inflation）与储备倾斜极值状态。
3. **类型化内存态射动作空间 $\mathcal{A}(s)$（零文本 IR）**：
   离散 RL 动作直接表示为指向 `.lep` 内存 Arena ID 的强类型指针：
   - `Step(ContractId, RegionId, ChainId)`：调用当前 $J_{t,i}$ 下 `ROBDD` 余子式非假（或紧邻前沿）的区域态射；
   - `Splice(ContractId, CallInstanceId, \tau_{\text{cb}})`：执行前段 $\Phi^{\text{pre}}_c$ 至可重入切点 `CallInstanceId`，嵌入回调子态射 $\tau_{\text{cb}}$ 后恢复 $\Phi^{\text{post}}_c$；
   - `CommitTx`：当路由帧有偿付能力且不回滚时，将 $J_{t,i}$ 封账提交为 $W_{t+1}$。
   - *从离散动作树中剥离的确定性机制*：历史返回值与存储字到 `CalldataWord` 槽位的传递由每状态**类型化观测寄存器池**经 `ReducedProduct::DstClosure` 在 Tier-0 自动合一；连续数值缩放统一交由双层前缀连续优化反射处理。

### 2.3 双层符号-具体级联执行与双层联合前缀连续优化反射

每次树转移 $(s, a)$ 在统一的单进程 Rust 管线中顺序通过以下级联：

1. **Tier-0 微秒级代数快路径（覆盖 ~95% 树边，`<20 µs`）**：
   - 通过倒排索引 `SlotFamily -> [GuardId, DivId]` 以 $O(|\Delta J|)$ 增量更新脏存储叶；
   - 饱和 `ReducedProduct(J)` 获得闭合参数域 $\Pi(J) = \prod_j (\text{TNum}_j, \text{Range}_j, \text{DBM})$；
   - 从 $\Pi(J)$ 采样代数种子：`DstClosure` 寄存器绑定、`RoundingDir` 舍入拐点边界（`num = 0, 1, den - 1, den, den + 1`）与区间极值端点；
   - 挂载极轻量 **`CallBoundaryRecorder`**（仅钩挂 `call`/`call_end`/`sload`，零逐指令回调开销）执行原生 `revm`，产出子检查点 $J'$ 与具体调用脊柱 $\sigma$。
2. **Tier-1 沿具体脊柱的按需惰性 $\theta_{\text{call}}$ `QF_BV`（仅 ~5% 树边）**：
   仅当 Tier-0 未能翻转目标前沿 `.lep` 守卫 $g \in \text{supp}(a)$ 时触发：
   - **已分片被调合约**：沿已记录的具体调用脊柱 $\sigma$，惰性调用 `lq::cross` 的参数化代入 $\theta_{\text{call}}$，将被调方 `Halt{Return, data}` 的 `.lep` `Term` DAG 内联至 $g$ 中未决的 `Term::ReturnData{call}` 叶子（绝不静态急切展开整个调用树）。
   - **未分片外部合约的输入污点二分律（Input-Taint Split）**：针对 Vyper、`via-IR` 或复杂内联汇编等未分片外部合约，检查 `NodeOp::Effect{Call, args}` 的 `.lep` 数据流：
     - 若 `args` 不含自由交易输入 $x$ 的污点：直接将 `ReturnData{call}` 接地为 $J$ 上的精确具体返回值；
     - 若 `args` 依赖 $x$：在进程内 `QF_BV` 中将 `ReturnData{call}` 编码为存在量词自由位向量 $r_{\text{call}}$（**零假 UNSAT**），求得候选目标 $r^*_{\text{call}}$ 后在 $\Pi(J)$ 上经原生 `revm` 割线/零阶精细化收敛 $|C_{\text{ext}}(J, f(x)) - r^*_{\text{call}}| \to 0$，当且仅当原生 `revm` 具体确认时接受子状态 $J'$（**零伪 SAT，零影子 EVM**）。
3. **双层联合前缀连续优化反射（$\approx 1.2\text{ ms}$）**：
   每当动作前缀 $\vec{a}_{1..k}$ 触及价值转移或余额变更 `.lep` 效应时，在所有连续前缀自由参数 $x_{1..k} \in \gamma(\Pi_{1..k})$ 上联合最大化攻击联盟净提取价值：
   $$\max_{x_{1..k} \in \gamma(\Pi_{1..k})} \Delta \mathcal{V}_{\text{net}}\big(\vec{a}_{1..k}(x_{1..k}); W_0\big)$$
   直接利用 `.lep` `GuardNode` 区间边界、有符号比较/除法标记（`SLt`/`SDiv`）与 `RoundingDir` 拐点坐标，在原生 `revm` 中执行尺度不变二进搜索与坐标交替精细化（约 64 次具体求值 $\approx 1.2\text{ ms}$），彻底解决第 1 步闪电贷规模 $x_1$ 决定第 3 步提取上限的跨步耦合优化问题。

### 2.4 进程内商化超图 MPNN、闭环 Gumbel-PUCT 与深度 $\ge 2$ 因果锥 HER

1. **进程内 ~1.5M 关系消息传递指针-价值网络（$f_\theta$）**：
   - 在固定静态嵌入 $E_{\text{static}}$ 之上，增量动态头仅更新脏 `SlotFamily` 值、活跃 `ROBDD` 余子式位、`div_sign_regime` 与帕累托极值比率差、挂起 $\Phi^{\text{post}}$ 上下文及活跃 `UnsatCore` 标记（单次进程内推理延迟 `<50 µs–0.15 ms`），输出态射指针残差 logits 与目标达成概率：
     $$f_\theta\big(\mathcal{H}_{\text{lep}}(s), g\big) \mapsto \big(\ell_\theta(a \mid s, g),\; V_\theta(s, g) \in (0, 1)\big)$$
2. **Day-0 零参数因果跳距结构先验 + 神经残差**：
   $$\log P(a \mid s, g) = -d_{\mathcal{H}_{\text{lep}}(s)}(a, g) + \ell_\theta(a \mid s, g), \qquad \ell_{\theta_0} \equiv 0$$
   其中 $d_{\mathcal{H}_{\text{lep}}(s)}(a, g) \in \mathbb{N}$ 是活跃 `.lep` 因果读写超图上从态射 $a$ 的写效应到目标 $g$ 读锥的无权最短路径跳距。初始化 $\ell_{\theta_0} \equiv 0$ 时，系统在 **Day-0 零预训练权重、零手工特征调参**下即可沿精确代数因果锥开展有向搜索。
3. **闭环 Gumbel-PUCT 与完备跨合约 UNSAT 兄弟掩码**：
   - 漏洞挖掘期以 $g = \varphi_{\text{econ}}$ 为条件，运行 Gumbel-Top-$k$ 顺序折半树搜索（每步 $N = 16\text{–}32$ 次模拟）。
   - **完备兄弟掩码定理**：当 $(s, a)$ 返回 `UNSAT` 且经 $\theta_{\text{call}}$ 提升后的最小核心读锥 $U$ **100% 由闭合分片 `(ContractId, SlotFamily)` 叶子构成**（零未分片存在量词 `ReturnData`）时，在状态 $s$ 处完备掩码所有满足 $\text{Writes}(a') \cap U = \emptyset$ 的兄弟态射 $a'$，直至 $U$ 中至少一个槽位家族被改写。
4. **零魔法权重损失与深度 $\ge 2$ 跨态射因果锥 HER**：
   - 实现 $\Delta\mathcal{V}_{\text{net}}(W_0 \to W_T) - C_{\text{gas}} > 0$ 的轨迹产出经济正样本 $(g = \varphi_{\text{econ}}, z = 1)$；
   - 翻转**深度 $\ge 2$ 跨态射前沿守卫 $g^*$**（在 $W_0$ 深度 1 处可证 `UNSAT`，且前缀 $\tau_{1..k-1}$ 至少写入 $g^*$ 最小 UNSAT 读锥中 1 个 `SlotFamily`）的轨迹，在事后重标定为结构正样本 $(g = g^*, z = 1)$（天然过滤 1 步常规 `deposit → withdraw` 噪声）；
   - 纯粹通过二元交叉熵与 Gumbel 改进策略 KL 散度联合训练，**零标量奖励塑形权重**：
     $$\mathcal{L}(\theta) = \mathbb{E}_{(s, g, \pi_{\text{Gumbel}}, z) \sim \mathcal{D}_{\text{econ}} \cup \mathcal{D}_{\text{HER}(d \ge 2)}} \Big[ \text{BCE}\big(V_\theta(s, g), z\big) + D_{\text{KL}}\big(\pi_{\text{Gumbel}}(\cdot \mid s, g) \,\|\, \pi_\theta(\cdot \mid s, g)\big) \Big], \quad z \in \{0, 1\}.$$

### 2.5 唯一清算锚定经济守恒判决器 $\varphi_{\text{econ}}$ 与机械轨迹 PoC 合成

1. **唯一确证准则（$\varphi_{\text{econ}}$）**：从初始状态 $W_0$ 到已提交终态 $W_T$ 的全程无回滚具体 `revm` 执行，经链上真实流动性池可执行清算锚定后，攻击者联盟净计价资产满足：
   $$\Delta \mathcal{V}_{\text{net}}(W_0 \to W_T) - C_{\text{gas}} > 0$$
   彻底免疫自发空气币通胀、未平仓闪电贷幻觉与抽象符号失真（构造上 **`0%` `sat_spurious`**）。
2. **机械交易轨迹 Foundry PoC 发射**：一旦 $W_T$ 通过 $\varphi_{\text{econ}}$ 终判，直接将 $(W_0 \to W_T)$ 已提交交易序列、区块环境步进与路由回调分派表机械序列化为确定性重放工件与自包含 Foundry 验证工程（`src/Attacker.sol`、`test/PoC.t.sol`、`foundry.toml`），无需任何按漏洞类别硬编码的 PoC 模板，并支持 `loom-fuzz replay` 与 `forge test --fork` 一键独立复核。

---

## 3. 单进程数据流总览

```mermaid
flowchart TD
    A["输入: (目标合约簇 / Fork Block B-1)"] --> B["1. 进程内 .lep 拓扑闭合与静态超图编译<br/>EIP-1167/1967/Beacon/Diamond + 存储/调用闭包<br/>loom-evm v0.21.0 .lep → H_lep 静态嵌入 E_static"]
    B --> C["2. 三层 CoW revm 42 状态树 T<br/>W_t (跨交易) / J_{t,i} (交易内 TSTORE & 闪电贷) / (J_p, Φ^post) (回调裂解)<br/>Σ_lep(J) ROBDD 余子式 + 双槽帕累托 Div 极值归档"]
    C --> D["3. 闭环 Gumbel-PUCT (N=16–32) + ~1.5M 超图指针-价值 MPNN<br/>log P(a|s,g) = -d_{H_lep}(a,g) + l_θ(a|s,g)<br/>类型化内存态射: Step / Splice / CommitTx + 完备 UNSAT 兄弟掩码"]
    D --> E["4a. Tier-0 微秒级快路径 (~95%, <20 µs)<br/>增量 ReducedProduct(J) + DstClosure 绑定 + RoundingDir 拐点种子<br/>原生 revm + CallBoundaryRecorder → (J', 具体脊柱 σ)"]
    E -->|"前沿守卫未满足 (~5%)"| F["4b. Tier-1 脊柱惰性 θ_call QF_BV<br/>已分片被调方: 沿 σ 惰性内联 Halt{Return}<br/>未分片外部合约: 输入污点二分律 + 原生 revm 割线闭合"]
    E -->|"触及价值/余额效应"| G["4c. 双层联合前缀连续优化反射 (~1.2 ms)<br/>原生 revm ~64 次求值最大化 ΔV_net(x_{1..k}; W_0)"]
    F --> G
    G -->|"更新状态树 & 深度 ≥ 2 因果锥 HER 回放缓冲"| C
    G -->|"CommitTx 达终态 W_T"| H["5. 唯一清算锚定经济守恒判决器 φ_econ<br/>具体 revm 确认 ΔV_net(W_0 → W_T) - C_gas > 0 (0% 伪 SAT)<br/>机械序列化确定性 PoC JSON + 自包含 Foundry 工程"]
```

---

## 4. Rust 工作区模块职责与 `v0.4` 单进程演进边界

| 模块 | 路径 | `v0.4` 单进程职责边界 |
|---|---|---|
| `loom-fuzz-bridge` | [`crates/bridge/`](../crates/bridge/) | 进程内直连 `loom-evm v0.21.0` `.lep`：链上代理/存储/调用协议簇自动拓扑闭合（按 `codehash` 去重）、前向区域内存 SSA 态射与回调裂解视图投影、商化效应超图 $\mathcal{H}_{\text{lep}}$ 构建、增量 `ReducedProduct` / `ROBDD` 余子式索引与 `lq::{world,cross}` 桥接。 |
| `loom-fuzz-state` / 执行与 RL 内核 *(正由 [`crates/cegis/`](../crates/cegis/) 收敛整合)* | [`crates/cegis/`](../crates/cegis/) | 三层 CoW `revm 42` 状态树 $\mathcal{T}$ 与 $\Sigma_{\text{lep}}(J)$ 双槽帕累托语料库、Tier-0 `<20 µs` 代数快路径（含 `CallBoundaryRecorder`）、Tier-1 具体脊柱惰性 $\theta_{\text{call}}$ `QF_BV`（含未分片输入污点二分律）、双层联合前缀连续优化反射，以及进程内 ~1.5M 商化超图 MPNN + Gumbel-PUCT + 深度 $\ge 2$ 因果锥 HER 闭环引擎。 |
| `loom-fuzz-oracle` | [`crates/oracle/`](../crates/oracle/) | Fail-closed 清算锚定经济守恒判决器 $\varphi_{\text{econ}}$（$\Delta\mathcal{V}_{\text{net}}(W_0 \to W_T) - C_{\text{gas}} > 0$，构造上 `0%` `sat_spurious`）与确定性重放契约。 |
| `loom-fuzz-pocgen` | [`crates/pocgen/`](../crates/pocgen/) | 零模板机械交易轨迹 Foundry PoC 合成器：直接从已确认 $(W_0 \to W_T)$ 提交交易与路由回调轨迹生成 `src/Attacker.sol`、`test/PoC.t.sol`、`foundry.toml` 与离线/分叉验证脚本。 |
| `loom-fuzz-cli` | [`crates/cli/`](../crates/cli/) | 单二进制命令行入口：在线闭环有状态 RL 漏洞挖掘（Day-0 零参数先验或加载 ~1.5M MPNN 权重）、离线 `fork_cache` 自博弈训练、`replay` 独立确定性复核与 `exploit` Foundry PoC 生成验证。 |
| 离线归档采集工具 | [`python/`](../python/) | **仅限离线数据采集与辅助离线打包**（Machine A 归档节点 `B-1` 状态快照、`code_cache`、`manifests` 与隔离审计工具）；**严禁进入模糊测试与在线搜索运行期闭环**。 |

---

## 5. 文档导航

| 文档 | 说明 |
|---|---|
| **[`README.md`](../README.md)** | 项目英文总览、快速开始与当前实现及 `v0.4` 迁移状态说明。 |
| **[`docs/design.md`](design.md)** | **`v0.4` 主数学与系统设计规范**：第一性原理审计账本、`.lep` 代数与 RL 严格边界、三层 CoW 状态树与 $\Sigma_{\text{lep}}$ 商集、双层级联与输入污点二分律、~1.5M 超图 MPNN + Gumbel-PUCT + 深度 $\ge 2$ HER 完整形式化定义。 |
| **[`docs/architecture.md`](architecture.md)** | 本文档：单进程五大核心子系统架构、数据流图与工作区模块职责边界。 |
| **[`docs/training-and-data-plan.md`](training-and-data-plan.md)** | **双机归档数据采集与单卡 RTX 4090 在线有状态 RL 训练计划**：`phase0_1k` 已验证资产复用、双支柱主网数据集与零泄漏隔离铁律、Machine A 采集门禁及 Machine C 训练评估运行手册。 |
