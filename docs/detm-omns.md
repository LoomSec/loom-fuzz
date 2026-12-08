# DETM + OMNS：基于 `.lep` 半代数算子半群的神经符号多步攻击合成设计规范

> **状态**：设计规范（`v0.3` 路线图，尚未合入 `v0.2.0` 发行版）。本文档定义 `loom-fuzz` 下一代多步状态、跨合约组合与重入攻击合成的数学模型（**DETM**）与同构 AI 求解器（**OMNS**），以及在现有 5-crate 工作区内的增量落地契约。

---

## 1. 为什么传统 Fuzzing 与通用 RL 在复杂 DeFi 漏洞上失效

`loom-fuzz v0.2.0` 通过双向 ICFG 势能 + 三级混合求解器（`ReducedProduct`/Hensel/Keccak256 → 污点坐标下降 → 增量 `QF_BV` SMT）已经能高速攻克单步及浅层 2 步漏洞；但在真实的高价值 DeFi 攻击（多步状态布置、跨协议套利/清算、回调重入与只读重入 Read-Only Reentrancy）中，传统黑盒变异和通用强化学习（PPO / MuZero / LLM 试错）会同时撞上四道硬墙：

1. **稀疏奖励与指数序列爆炸**：设协议拓扑中存在 $K$ 个可调用入口（跨多个代理/库/池子合约），长度为 $L$ 的攻击链搜索空间为 $O(K^L)$；在最后一步触发利润或坏状态之前，中间布置步的收益增量恒为 $0$。
2. **非交换回调嵌套（Reentrancy / RoR）**：单笔交易内部的 `CALL` 回调把函数执行劈成前后两半——必须在外部合约状态**尚未写回的半提交中间态**切入另一个合约或另一入口，传统按交易粒度建模的 MDP 根本无法表达这种非交换算子嵌套。
3. **256 位耦合守卫壁垒**：智能合约的路径条件是 $\mathbb{Z}/2^{256}\mathbb{Z}$ 上的模算术、位掩码与 `KECCAK256` 映射槽等式，任何连续采样策略都几乎以概率 $0$ 命中精确边界。
4. **冷启动与闭源泛化**：真实链上审计面对的是从未见过的闭源/定制协议字节码，不能依赖“提前在同类合约上训百万步”的离线黑盒策略。

**核心洞察**：`loom-evm` 产出的 `.lep`（Loom Execution Program，特别是零内存闭合后的 `.lep`）**本身已经是合约的闭式分段半代数迁移模型**。与其把合约当黑盒去拟合环境，不如直接把数学模型与神经网络构建在 `.lep` 的代数结构之上。

---

## 2. 数学模型：DETM（Defect-Energy Transport on Semialgebraic Guard Manifolds）

**DETM（半代数守卫流形上的缺陷能量传输）** 将多合约 EVM 状态空间与 `.lep` 程序语义形式化为一个**带回调裂解的分段半代数算子半群**，并将多步攻击搜索转化为**守卫缺陷能量场上的最小作用量传输问题**。

### 2.1 状态空间与 `.lep` 闭式分段算子

给定由多合约拓扑（`DeploymentManifest` / `loom topology`）确定的协议闭合体 $\mathcal{C} = \{c_1, \dots, c_M\}$：

- **世界状态** $W \in \mathcal{W}$ 由所有相关合约的活跃存储槽（含静态槽与 `SlotRoot` 索引的映射槽）及余额/总供给向量组成，每个槽位取值于 $\mathbb{Z}/2^{256}\mathbb{Z}$。
- 经 `loom-evm` 分析得到的每个可调用入口 $e = (c, \text{selector})$ 对应有限条由支配守卫划分的代数分支 $\mathcal{P}(e)$：
  $$\Phi_e(W, x) = \begin{cases} F_{e,p}(W, x), & (W, x) \in \mathcal{G}_{e,p},\quad p \in \mathcal{P}(e), \\ \bot\ (\text{revert}), & \text{otherwise}. \end{cases}$$
  其中：
  - $x \in \mathcal{X}_e$ 为由静态 ABI 文法反编译器恢复的精确结构化参数（含 `msg.sender`、`msg.value`、嵌套动态元组/数组）；
  - $\mathcal{G}_{e,p} = \{(W, x) \mid \bigwedge_{j} g_{e,p,j}(W, x) = \text{true}\}$ 为该分支的**半代数守卫流形**（由 `.lep` 的 `Guard` 作用域链精确导出）；
  - $F_{e,p}$ 为该分支的**闭式状态迁移算子**（由 `.lep` 的 `SSTORE` / `CALL` 效果表达式直接导出，经零内存闭合后不含悬空内存读）。

所有入口算子在复合运算下生成协议的**状态迁移半群** $\mathcal{S}(\mathcal{C}) = \langle \{\Phi_e\} \rangle$。

### 2.2 非交换回调裂解（Reentrancy 与 Read-Only Reentrancy 的统一代数表达）

当入口 $e$ 的某条路径在执行点 $k$ 发出可由攻击者接管的外部调用（如 ERC-777/ERC-721/ETH `receive` 回调、闪贷回调、自定义 `target.call`）时，DETM 不将其视作黑盒原子算子，而是在 `.lep` 控制流上直接做**非交换裂解**：

$$\Phi_e(W, x) \;=\; \Phi_e^{\text{post}}\!\Big(\cdot,\; x,\; \kappa\Big) \;\circ\; \Phi_e^{\text{pre}}(W, x)$$

其中 $\kappa$ 为调用帧的局部延续上下文（栈/内存快照与已写入但尚未最终一致的存储中间态 $W_{\text{mid}} = \Phi_e^{\text{pre}}(W, x)$）。

由此，**任意重入与只读重入攻击**在半群 $\mathcal{S}(\mathcal{C})$ 中都只是普通的**中态插入复合**：

$$W' = \Phi_{e_1}^{\text{post}}\!\Big(\Phi_{e_k} \circ \cdots \circ \Phi_{e_2}\big(\Phi_{e_1}^{\text{pre}}(W_0, x_1)\big)\Big)$$

- 若 $e_2$ 为另一合约 $c_2$ 的读取/借贷/清算入口，且在 $W_{\text{mid}}$ 上读取到 $c_1$ 尚未更新的陈旧不变量（如 LP `getRate` / 虚拟价格），即精确捕获 **Cross-Contract Read-Only Reentrancy**；
- 回调深度由预算上限 $D_{\max}$ 控制，无需手写任何针对特定协议的重入模板。

### 2.3 守卫缺陷能量场（Guard Defect Energy Field）

为了消除多步路径的“0/1 悬崖奖励”，DETM 在任意状态-输入对 $(W, x)$ 与守卫集合 $\mathcal{G}$ 上定义严格非负的**代数缺陷能量（Defect Energy）** $\Delta_{\mathcal{G}}(W, x) \ge 0$：

$$\Delta_{\mathcal{G}}(W, x) = \sum_{g \in \mathcal{G}} w_g \cdot d_{\text{alg}}\big(g(W, x)\big), \qquad \Delta_{\mathcal{G}}(W, x) = 0 \iff (W, x) \in \mathcal{G}$$

其中原子谓词距离 $d_{\text{alg}}$ 针对 EVM 256 位语义构造（对数压缩防量级支配）：

- 等式 $a = b$：$d_{\text{alg}} = \log_2\big(1 + |a - b|_{\bmod 2^{256}}\big) + \alpha \cdot \text{popcount}(a \oplus b)$；
- 不等式 $a < b$（无符号/有符号各自按真实位宽）：$a < b$ 时为 $0$，否则 $\log_2(1 + a - b + 1)$；
- 映射非零守卫 $\text{SLOAD}(\text{keccak}(k \Vert s)) \ne 0$：当且仅当槽值非零时为 $0$，否则赋予结构罚项并标记槽根 $s$ 的写者集合 $\text{Writers}(s)$（直接来自 `RawDepGraph`）。

对于长度为 $L$ 的候选算子序列 $\pi = \big((e_1, x_1), \dots, (e_L, x_L)\big)$ 及其轨迹 $W_0 \xrightarrow{\Phi_{e_1}} W_1 \cdots \xrightarrow{\Phi_{e_L}} W_L$，总缺陷作用量定义为：

$$\mathcal{J}(\pi) \;=\; \sum_{t=1}^{L} \gamma^{L-t}\,\Delta_{\mathcal{G}_{e_t, p_t}}(W_{t-1}, x_t) \;+\; \beta \, E_{\mathcal{T}}(W_L)$$

其中终点目标能量 $E_{\mathcal{T}}(W_L)$ 统一涵盖两类目标：
1. **漏洞见证目标（Witness Target）**：到达目标 `(code_addr, pc)` 且非 revert 退出，同时满足族 oracle 证据谓词（与现有双向 ICFG 势能 $F$ 兼容，$F=0 \iff E_{\mathcal{T}}=0$）；
2. **经济净值目标（Economic Profit Objective）**：攻击者净资产变化 $\Delta V_{\text{net}}(W_L, W_0) = V_{\text{att}}(W_L) - V_{\text{att}}(W_0) - \text{cost}_{\text{gas}}$，目标能量 $E_{\text{econ}} = \max\!\big(0,\; \tau - \Delta V_{\text{net}}(W_L, W_0)\big)$。

当且仅当 $\mathcal{J}(\pi) = 0$ 时，序列 $\pi$ 构成**无 revert、全守卫满足、且通过目标判定的精确攻击见证**。

### 2.4 反向回拉（Symbolic Pullback）与障碍

对于单步或线性可逆的简单 `.lep` 算子，$W_L$ 上的目标守卫 $\mathcal{G}_{\text{goal}}$ 可以经由最弱前置条件回拉 $\Phi_e^*(\mathcal{G}_{\text{goal}})$ 精确求逆；但当步数 $L \ge 3$ 且中间穿插非线性池子曲线（恒定乘积、集中流动性、利率复利）与分支组合时，纯符号回拉会发生表达式爆炸。这正是需要 **OMNS** 的唯一且精确的数学位置。

---

## 3. 同构 AI 模型：OMNS（Operator-Manifold Neural Solver）

**OMNS（算子流形神经求解器）** 不把神经网络当成黑盒动作分类器或外部聊天提案器，而是构造一个**与 DETM 半群同态的轻量潜空间算子系统**，用可微伴随反演指导离散多步骨架搜索，并由既有符号/SMT 求解器完成 256 位精确闭合。

### 3.1 半群同态潜算子（Semigroup-Homomorphic Latent Operators）

OMNS 包含三个严格受 `.lep` 拓扑约束的轻量组件：

1. **槽图状态编码器 $\mathcal{E}_\theta(W) \in \mathbb{R}^d$**
   将活跃存储槽集合（以 `(contract_id, SlotRoot, value_features)` 表达，含对数幅值、零/非零位、与初始态差分及余额比例）编码为低维潜向量 $z \in \mathbb{R}^d$（典型维度 $d \in [64, 128]$，CPU 微秒级推理）。
2. **结构条件潜算子 $\mathcal{O}_{e,p,\theta}(z, u)$**
   对每个 `.lep` 入口分支 $(e, p)$（以及裂解后的半算子 $e^{\text{pre}}, e^{\text{post}}$），根据其 `.lep` 读写槽稀疏掩码 `RawDepGraph(e, p)` 构造**稀疏门控仿射/残差算子**：
   $$z_{t} = \mathcal{O}_{e_t, p_t, \theta}(z_{t-1}, u_t) = z_{t-1} + M_{e_t,p_t} \odot \big(A_{e_t,p_t} z_{t-1} + B_{e_t,p_t} u_t + b_{e_t,p_t}\big)$$
   其中 $M_{e_t,p_t}$ 为由 `.lep` 静态写集决定的硬稀疏掩码（不写某槽的算子**在结构上不可能改动**该槽对应的潜分量），$u_t \in \mathbb{R}^{m_e}$ 为结构化参数摘要向量。
   训练/校准目标强制满足**半群同态不变性**与**裂解相容性**：
   $$\mathcal{L}_{\text{hom}} = \big\|\mathcal{O}_{e_2} \circ \mathcal{O}_{e_1}(\mathcal{E}(W)) - \mathcal{E}(\Phi_{e_2}(\Phi_{e_1}(W)))\big\|_2^2 + \big\|\mathcal{O}_e^{\text{post}} \circ \mathcal{O}_e^{\text{pre}}(z) - \mathcal{O}_e(z)\big\|_2^2$$
3. **缺陷能量势能头 $\hat{\Delta}_\theta(z, u; \mathcal{G})$**
   预测潜状态 $z$ 在目标守卫流形 $\mathcal{G}$ 上的连续缺陷能量，用于快速剪枝与伴随初始化。

### 3.2 庞特里亚金伴随反向控制（Pontryagin Adjoint Pullback）

给定当前未能通过的目标缺陷 $E_{\mathcal{T}}(z_L) > 0$ 或某步被挡住的支配守卫 $\Delta_{\mathcal{G}_{e_t}}(z_{t-1}, u_t) > 0$，OMNS 不盲目向前随机 rollout，而是沿着算子链**反向传播离散伴随协态（Adjoint Co-State）** $\lambda_t \in \mathbb{R}^d$：

$$\lambda_L = \nabla_{z_L} \hat{E}_{\mathcal{T}}(z_L), \qquad \lambda_{t-1} = \left(\frac{\partial \mathcal{O}_{e_t, p_t}}{\partial z_{t-1}}\right)^{\!\top} \lambda_t + \nabla_{z_{t-1}} \hat{\Delta}_{\mathcal{G}_{e_t}}$$

对任意待插入的前置算子（或回调中态插入算子）$e'$，其一阶降能潜力由内积直接给出：

$$\text{Gain}(e' \text{ at } t) \;=\; \max_{u'} \Big\langle -\lambda_t,\; \mathcal{O}_{e'}(z_{t-1}, u') - z_{t-1} \Big\rangle - \eta \, \hat{\Delta}_{\mathcal{G}_{e'}}(z_{t-1}, u')$$

这一步同时解决两个核心难题：
- **跨步信用分配**：协态 $\lambda_t$ 直接标出“为了消除第 $L$ 步的守卫缺口，第 $t$ 步的哪些状态维度必须往哪个方向移动”；
- **回调裂解插入点选择**：当 $\lambda_t$ 在 $W_{\text{mid}} = \Phi_{e_1}^{\text{pre}}(W_0)$ 上与某外部入口 $e_2$ 的瞬时方向正对齐时，自然生成 $e_1^{\text{pre}} \to e_2 \to e_1^{\text{post}}$ 的重入骨架。

### 3.3 零预训练在线秩-1 校准（Online Test-Time Operator Calibration）

为了彻底摆脱对离线大数据集预训练的依赖，OMNS 在 fuzz 执行环内嵌了**零预训练在线校准**：

1. 在没有任何离线权重时，算子矩阵 $A_{e,p}, B_{e,p}$ 直接从 `.lep` 静态线性/单调依赖符号与 `RawDepGraph` 掩码解析初始化；
2. 每当 `revm` 真实执行一步 $(W_{t-1}, e_t, x_t) \to (W_t^{\text{real}}, \text{StateDiff})$，立即计算观测潜残差：
   $$r_t = \mathcal{E}(W_t^{\text{real}}) - \mathcal{O}_{e_t, p_t}(z_{t-1}, u_t)$$
3. 对算子参数执行一次 $O(d^2)$ 的**递推最小二乘 / Sherman-Morrison 秩-1 更新**（在 Rust 原生 f32/SIMD 下耗时 $< 10\,\mu\text{s}$，零 Python/GPU 依赖）：
   $$\Theta_{e_t, p_t} \leftarrow \Theta_{e_t, p_t} + \frac{r_t \, \phi_t^\top P_{e_t}}{\gamma_{\text{forget}} + \phi_t^\top P_{e_t} \phi_t}$$
   使得 OMNS 在面对**全新闭源合约**的前几十次真实执行内就能迅速收紧潜算子误差；若提供可选预训练权重 `--policy <file>`，则作为更优初值进一步加速冷启动。

### 3.4 符号-具体精确闭合（Never Guessing 256-bit Calldata）

OMNS **永远不负责直接输出原始 256 位 calldata 字节**。完整闭环严格分工：

```
.lep (Zero-Memory Closure) + DeploymentManifest / Topology
   │
   ▼  [Bridge]
   提取分段算子骨架 Φ_e、回调裂解点 (Φ_e^pre, Φ_e^post)、RawDepGraph、支配守卫 G_{e,p}
   │
   ▼  [OMNS Planner]
   潜算子复合 + 伴随协态 λ_t 反向排序 → 输出 Top-K 多步/回调骨架 π = [e_1, ..., e_L]
   │
   ▼  [Existing 3-Stage Hybrid Solver]
   Stage A (ReducedProduct / Hensel / Keccak256)
     → Stage B (Taint Coordinate Descent)
     → Stage C (Incremental QF_BV SMT: yices-smt2 / z3)
   将骨架闭合为精确 256-bit TxSequence (含回调部署与 DeFi 前置条件)
   │
   ▼  [revm Fast/Diagnostic Execution]
   真实执行 → 产出精确 StateDiff + Failing Guard Operands
   ├─ 反馈给 OMNS 做在线秩-1 校准（修正 O_e 误差）
   └─ 送入 Fail-Closed Oracle（Witness + 经济净值双校验）
         │
         ▼  [Confirmed]
   确定性 poc.json (loom-fuzz-poc@2) → Foundry L3 / ProfitTest (forge test 绿灯)
```

---

## 4. 在现有 5-Crate 工作区中的增量集成规划

DETM + OMNS 完全沿用 `loom-fuzz` 现有 5 个 crate 的职责边界，**不新建外部服务、不引入 Python 运行时依赖、不破坏 `v0.2.0` 的确定性重放契约**：

| Crate | 增量模块（Planned） | 与现有接口的衔接 |
|---|---|---|
| `loom-fuzz-bridge` | `operator.rs`（`.lep` 分段算子与回调裂解点提取）、`topology.rs`（消费 `loom topology` 多合约拓扑清单） | 复用 `FuzzAnalysis`、`RawDepGraph` (`raw_dep.rs`)、`ReducedProduct` 与 `abi_decompile.rs` |
| `loom-fuzz-engine` | `detm/`（守卫缺陷能量场 $\Delta_{\mathcal{G}}$ 与状态差分编码）、`omns/`（纯 Rust SIMD 潜算子、伴随反向控制、在线秩-1 校准、多步/回调骨架调度） | 复用 `WorkerVm::exec_fast_step`、`export_merged_diff`、`DiagnosticInspector`、三级求解器与 `CampaignSession::run_slice` |
| `loom-fuzz-oracle` | `econ.rs`（跨资产净值增量 $\Delta V_{\text{net}}$ 审计与只读重入中态不变量判定） | 扩展现有 23 族 fail-closed oracle 与 `loom-fuzz-poc@2`（向后兼容） |
| `loom-fuzz-pocgen` | 扩展 `l3.rs` / `profit.rs` 支持任意深度回调重入合约（`Attacker.sol` 状态机钩子）与跨合约拓扑部署 | 复用现有 `forge test` 绿灯终判与 `anvil --fork-header` 代理 |
| `loom-fuzz-cli` | 新增多合约拓扑入口、DETM+OMNS 多步规划开关、可选离线权重加载与轨迹导出（用于离线同态预训练与消融实验） | 保持 `run` / `replay` / `exploit` / `bench` 四命令与确定性 `replay` 契约不变 |

---

## 5. 分阶段实现与验证里程碑

每一阶段必须以**真实 DeFiHackLabs / 主网 Fork 基准对照实验**验收，不跳过验证直接合入：

1. **M1 — 确定性 DETM 算子提取与缺陷能量场（无神经网络基线）**
   - 在 `bridge` 从零内存闭合后的 `.lep` 提取分段算子摘要与回调裂解点；
   - 在 `engine` 实现精确 $\Delta_{\mathcal{G}}(W, x)$ 与基于 `RawDepGraph` 的多步/回调骨架展开；
   - **验收标准**：纯符号+能量场基线在不降速的前提下，复现并突破现有单步/2步上限。
2. **M2 — 零预训练 OMNS 在线算子求解器（纯 Rust CPU）**
   - 实现潜算子 $\mathcal{O}_{e,p}$、伴随协态 $\lambda_t$ 排序与 Sherman-Morrison 在线秩-1 校准；
   - **验收标准**：在多步状态与重入基准（含 Read-Only Reentrancy 跨合约案例）上，相对 M1 与 `v0.2.0` UCB1 基线显著提升 `confirmed` 数量与中位求解速度，单次校准开销 $< 10\,\mu\text{s}$。
3. **M3 — 经济净值 Oracle 与 L3 回调攻击合约合成**
   - 打通 `econ` 净值目标与 `pocgen` 多合约/回调状态机 `Attacker.sol` 合成，全量 `replay` 100% 一致且 `forge test --fork` 绿灯。
4. **M4 — 可选离线同态预训练与消融评估**
   - 导出真实 fuzz 轨迹，离线训练通用结构编码器权重（可选加载），发布完整的 Before / After 基准对比报告并升级 `v0.3.0`。
