# Neural CEGIS over Zero-Memory `.lep`：`loom-fuzz v0.3` 统一架构与协议规范

> **状态**：`v0.3` 正式架构主规范与跨模块接口契约（Rust `crates/{bridge,cegis,oracle,pocgen,cli}` 与 GPU `python/loom_synth/` 的唯一权威契约）。
> **定位**：彻底废除全部多阶段启发式求解梯子（无 Stage 0/A/B/C/D、无启发式分支距离权重、无硬编码 Uniswap V2/V3 兑换公式、无硬编码 `responder`/`token1` 桩、无 CPU 降级兼容代码），将自动化以太坊漏洞见证与攻击合成还原为**两个数学正交核心组成的单一 CEGIS（Counterexample-Guided Inductive Synthesis）闭环**。

---

## 1. 第一性原理：两个正交核心，一个 CEGIS 闭环

智能合约多步与跨合约漏洞发现（含多步状态布置、经典重入、跨合约只读重入 Read-Only Reentrancy、闪电贷与价格操控、自定义回调与复杂嵌套 ABI）在数学上自然分解为两个完全正交的子问题：

1. **离散控制骨架组合问题（NP-hard 离散搜索）**：决定“按什么顺序调用拓扑闭包 $\mathcal{C} = \{c_0, \dots, c_{M-1}\}$ 中的哪些合约入口，以及在哪个外部调用点 $k$ 切入非交换回调 `splice`”。该维度结构强、组合深，但无需触碰 256 位数值细节。
2. **连续/位向量数值闭合问题（`revm` 内精确字节级 Concolic 符号执行 + `QF_ABV` 分支取反求解）**：给定一个具体的离散控制骨架 $\sigma \in \lambda_{\text{EVM}}$，不再做容易与 `revm` 产生语义漂移的静态离线展开，而是直接在真实分叉 `revm 42` 中挂载 1-to-1 影子符号 EVM（`ConcolicInspector`），沿 `.lep` 精确双向 ICFG 执行世代式分支取反（DART / SAGE / KLEE 范式），将每条具体路径上的真实符号路径条件（天然穿透 `Proxy`/`Diamond`/`USDT`/`Uniswap`/循环/嵌套动态 ABI 与 `EXTCODEHASH`/`BALANCE`）直接编码为字节级 `QF_ABV` SMT 公式并由 Z3/Yices 求解。

由此，`loom-fuzz v0.3` 仅由**两个数学正交核心**构成：

```
                     ┌──────────────────────────────────────────────────────────┐
                     │ 自动链上拓扑闭合 C = {c_0, ..., c_{M-1}} (bridge/topology) │
                     │ + 零内存闭合 .lep 图、ABI 与双向 ICFG (bridge/*)           │
                     └───────────────────────────┬──────────────────────────────┘
                                                 │ ExportedGraph (JSON)
                                                 ▼
         ┌─────────────────────────────────────────────────────────────────────────┐
         │  Core 2: GPU Neural Skeleton Policy π_θ  (python/loom_synth/)           │
         │  • 置换等变异构 .lep Graphormer + SwiGLU 软 Token 投影 (M ∈ {32, 64})    │
         │  • 7B-BF16 / 4090-FP8 Code/Reasoning LoRA + λ_EVM 文法掩码批解码 (G=8)   │
         │  • 读取 .lep 图 + 历史最小 UNSAT Core U_{1..t} → 提案骨架 σ_{t+1}^{(1..G)} │
         └───────────────────┬─────────────────────────────────────────▲───────────┘
                             │ Batch Skeletons {σ_1, ..., σ_G}         │ MinimalUnsatCore U_t
                             ▼                                         │ (精确矛盾守卫子集)
         ┌─────────────────────────────────────────────────────────────────────────┐
         │  Core 1: Exact Byte-Level Concolic EVM inside revm 42 (crates/cegis)    │
         │  1. 在真实分叉 revm 42 中挂载 ConcolicInspector (1-to-1 影子符号栈/内存/  │
         │     跨合约 CALL/DELEGATECALL/STATICCALL 与受控回调返回值符号传播)         │
         │  2. 按 .lep 双向 ICFG 距离选择前沿分支 b_k，对前缀 ∧ ¬b_k (+ 非退化目标)   │
         │     在单个 QF_ABV SMT 求解器 (z3 / yices-smt2) 上做精确路径取反求解       │
         │     (映射 SLOAD 由 ForkDb 真实链上非零键接地，杜绝伪造余额)               │
         │     ├─ Unsat(MinimalUnsatCore U) ───────────────────────────────────────┘
         │     └─ Sat(concrete calldata x*, callback returns r*)
         │          │ 100% 字节级忠实于 revm，直接具体重放 + Fail-Closed Oracle
         │          ▼
         │        Confirmed (loom-fuzz-poc@3) → replay EXIT 0 → forge test --fork 绿灯
         └─────────────────────────────────────────────────────────────────────────┘
```

### 设计禁令（Strict Zero-Heuristic Invariants）

为确保系统简洁、可证明且在全新协议上无域偏置，`v0.3` 严格禁止以下一切启发式与历史包袱：

- **禁止** 多阶段求解器梯子（Stage 0 / Stage A Hensel / Stage B 坐标下降 / Stage C 兜底 / Stage D 补丁）——所有数值与返回字约束统一由**单一 `QF_ABV` SMT 内核**求解；
- **禁止** 人工调权重的启发式势能或分支距离公式（无 `1000 + d_pre + delta`、无人工衰减因子 $\gamma, \beta$）——所有反例信号均为 SMT 数学证明给出的**精确最小不可满足核（`MinimalUnsatCore`）**；
- **禁止** 硬编码任何 DeFi 协议公式或合约地址（无手写 Uniswap V2 恒定乘积逆、无硬编码 Router/Factory/Vault 拼接）——池子与路由的数学行为直接来自自动拓扑闭合编译出的 `.lep`；
- **禁止** 硬编码任何回调或返回值桩模板（无 `responder-sender`、无 `token1()`/`owner()` 猜测）——外部回调返回值是 `QF_ABV` 中的自由符号变量 $r_k$，由 SMT 求解出精确模型 $r_k^*$ 后机械合成最小分派字节码；
- **禁止** 纯 CPU 退化/离线兼容分支——`v0.3` 为纯粹的 **GPU-Native Neural CEGIS** 架构（仅在 `pytest` 单元测试中允许显式测试标志校验张量形状）。

---

## 2. 零内存闭合 `.lep` 与自动链上拓扑闭合

### 2.1 基于 `loom-evm` 零内存闭合的精确符号算子（`crates/bridge/src/operator.rs`）

`loom-evm`（`feat/zero-memory-closure`）通过 `Term::MapConcat`（shard tag `47`，字节级循环拼接闭合）、`Term::Splice`（分段字节覆盖）、`ChainDag` + $O(\log D)$ `MergeFootprint` 后支配树写足迹摘要、跨过程 **GFP**（`preserved_stack_slots` 三层格）与域敏感 **SROA**（`OutcomeMemEffect::field_outputs`），已将 EVM 字节码中的悬空内存读彻底消解。

因此，`bridge/src/operator.rs` 可直接从 `loom_evm::ep::Program::graph()` 为每个可调用入口 $e = (c, \text{selector})$ 提取精确的闭式分支算子集合 `Vec<BranchOperator>`：

- **路径守卫** `path_guards: Vec<GuardConstraint>`：精确带有 `(guard_id, pc, cond: Term, polarity: bool)` 的支配守卫合取；
- **状态写与读** `storage_writes: Vec<SymbolicWrite { slot: Term, value: Term, pc: u32 }>` 与 `storage_reads: Vec<Term>`；
- **非交换回调裂解点** `external_calls: Vec<ExternalCallSite>`：利用 `ep::graph::views::before` 将每个外部调用点 $k$（`EffectKind::{Call, Callcode, Delegatecall, Staticcall}`）精确切分为：
  - `pre_guards`、`pre_writes`（调用发出前已执行的守卫与半提交写集，生成中间态 $W_{\text{mid}}$）；
  - `target: Term`、`value: Term`、`input: Term` 及绑定该外部调用返回字的符号变量 `ret_var_id: u32`；
  - `post_guards`、`post_writes`（外部调用返回后依赖 `W_{\text{mid}}'` 与 `ret_var_id` 的后半段迁移）；
- **返回与终止语义** `return_data: Option<Term>` 与 `halts_normal: bool`（是否能到达 `STOP`/`RETURN`）。

这使非交换算子裂解
$$\Phi_e(W, x) \;=\; \Phi_e^{\text{post}}\!\big(\cdot,\; x,\; \kappa,\; r_k\big) \;\circ\; \Phi_e^{\text{pre}}(W, x)$$
完全成为 `.lep` 图上的**静态精确事实**，而非运行期猜测。

### 2.2 自动链上协议拓扑闭合（`crates/bridge/src/topology.rs`）

给定初始目标合约地址与分叉区块 `(victim_address, fork_block)`，`topology.rs` 通过 `StateFetcher` trait（由 `crates/cegis` 的 `ForkDb` 实现）执行有界不动点拓扑发现：

1. **代理与切面解析**：自动识别 EIP-1967 逻辑槽/Beacon 槽、Legacy OZ 槽、Beacon `implementation()` 与 EIP-2535 Diamond `facetAddress(bytes4)`；
2. **存储与字节码引用提取**：扫描槽 `0..=16`、静态 `SlotRoot` 标量槽、打包 20 字节地址、字节码内嵌 `PUSH20` 地址及自适应窗口 `eth_getLogs` 关联地址，仅保留 `extcodehash != KECCAK_EMPTY` 的真实链上合约；
3. **按 `codehash` 去重并进程内编译 `.lep`**：将闭包 $\mathcal{C} = \{c_0, \dots, c_{M-1}\}$ 全部编译为 `ContractUnit` 并装入统一多合约 `AnalysisBundle`（包括所有关联池子、金库、预言机、路由与代币合约）。

---

## 3. 统一目标规范 $\varphi$（Unified Goal Specification）

CEGIS 内核对任意目标规范 $\varphi$ 一视同仁，统一编码为展开公式 $\Psi_{\sigma, \varphi}$ 的终态断言：

1. **主网实战主目标 — 经济守恒破坏 $\varphi_{\text{econ}}$**：
   $$\varphi_{\text{econ}}(W_L, W_0) \;\equiv\; \Delta V_{\text{net}}(W_L, W_0) > \tau_{\text{profit}}$$
   其中攻击者联盟 $\mathcal{A} = \mathcal{A}_{\text{EOA}} \cup \mathcal{A}_{\text{callback}}$ 的净价值增量严格以**终态 $W_L$ 上真实链上基准资产（ETH / WETH 及主网主流稳定币折算）的可执行清算价值**核算：
   - 扣除全部初始本金与交易 gas 成本；
   - 任何闪电贷或原子借贷必须在交易结束前归还（否则 `revm` 整体 revert）；
   - 无真实流动性池可变现的自铸造/空气代币清算价值恒为 $0$，从根本上杜绝伪盈利误报。
2. **可选形式化属性目标 — `loom-evm` 静态命中见证 $\varphi_{\text{loom}}$**：
   用于 `loom-evm` 全链高速漏斗预筛或未上线合约的冷审计（无主网资金池场景）：要求轨迹到达 `(contract, selector, target_pc)`、非 revert 退出，且满足对应 `loom-fuzz-oracle` 23 族 fail-closed 见证谓词。

---

## 4. 形式化骨架演算：$\lambda_{\text{EVM}}$ EBNF 语法与操作语义

### 4.1 规范 EBNF 语法（`python/loom_synth/lambda_evm.ebnf` 唯一真源）

GPU 策略 $\pi_\theta$ 仅输出受 EBNF 文法掩码严格约束的**离散控制骨架 $\sigma \in \lambda_{\text{EVM}}$**，绝不预测 256 位具体数值：

```ebnf
program    ::= step ( ";" step )* ;

step       ::= call_stmt
             | splice_stmt
             | let_stmt
             | env_stmt ;

call_stmt  ::= "call" "(" contract "," selector "," "[" arg_list? "]" "," "value=" expr ")" ;

splice_stmt::= "splice" "(" contract "." selector "@" call_site "<=" "[" step_list "]"
               ( "," "args=" "[" arg_list? "]" )?
               ( "," "value=" expr )? ")" ;

let_stmt   ::= "let" ident "=" ( "ret" "(" nat ")" | "log" "(" nat "," hex32 "," nat ")" ) ;

env_stmt   ::= "warp" "(" expr ")" | "roll" "(" expr ")" ;

step_list  ::= step ( ";" step )* ;
arg_list   ::= expr ( "," expr )* ;

expr       ::= hole
             | ident
             | role
             | contract
             | hex_lit
             | nat ;

hole       ::= "?" ident ;
contract   ::= "c" nat ;
selector   ::= "0x" hex8 ;
call_site  ::= nat ;
role       ::= "attacker" | "callback" | "zero" ;
```

**核心语义不变量**：

- **参数槽位精确对齐**：每个 `call(c<i>, 0x..., [args...], value=...)` 的参数个数与类型严格由 `bridge/abi_decompile.rs` 反编译出的 `FunctionAbi` 决定；任何标量或动态参数均可用符号洞 `?x_i` 占位，由 `crates/cegis` 的 SMT 求解器求取精确 256 位值。
- **非交换回调完全统一**：`splice(c<i>.<sel>@<k> <= [body])` 同时覆盖经典重入、跨合约只读重入（RoR）、闪电贷回调与任意自定义假池回调——外层经自动生成的回调合约调用 `c<i>.<sel>`，在调用点 `k` 处执行内嵌 `body`；若外层还检查回调返回值（如 `token1()`、`owner()` 或余额校验），SMT 内核将其作为自由符号变量 $r_k$ 联合求解，并由模型值 $r_k^*$ 自动编译出精确的回调分派字节码！
- **显式跨步因果绑定**：`let r_i = ret(step)` / `log(step, topic, idx)` 将前序步骤的返回字或事件字段绑定到后续步骤参数。

---

## 5. Core 1：`revm 42` 内精确字节级 Concolic 符号执行与 `QF_ABV` 求解内核（`crates/cegis`）

`crates/cegis` 彻底取代旧版启发式 `crates/engine` 与易漂移的离线静态展开，直接在 `revm 42` 真实主网分叉语义内部执行**精确字节级 Concolic 符号执行（`.lep` 双向 ICFG 引导的世代式分支取反 + 单一 `QF_ABV` SMT 求解）**，从构造上消除 `SMT vs. revm` 语义鸿沟：

### 5.1 1-to-1 影子符号 EVM 与跨合约精确传播（`concolic/sym.rs` + `concolic/inspector.rs`）

1. **哈希驻留符号值池（`SymArena` / `SymId`）**：
   - 具体值直接表示为 `SymExpr::Const(U256)` 并在构造期执行 $O(1)$ 常量折叠，非污染计算零符号开销；
   - 符号输入源严格建模为字节级与环境级原语：`CalldataByte { step, offset }`（在 SMT 中直接对应 `(Array (_ BitVec 256) (_ BitVec 8))` 字节数组 `cd_step`）、`CalldataSize { step }`、`CallValue { step }`、`CallbackRetWord { step, call_site, word_idx }` 与 `SymbolicSload { contract, slot_expr, concrete_val, mapping_preimage }`；
   - 完整覆盖全部 EVM 256 位算术、位运算、比较、移位、`SIGNEXTEND`、`Concat32`/`ExtractByte` 与 `Keccak`。
2. **帧同步影子执行（`ConcolicInspector`）**：
   - 在 `revm 42` 的 `call` / `call_end` / `step` / `step_end` 钩子中维护与真实 EVM 帧严格 1-to-1 同步的影子操作数栈与稀疏影子字节内存（具体字节直读 `revm` 内存）；
   - **天然跨合约传播**：对任意 `CALL`/`STATICCALL`/`DELEGATECALL`（`Proxy`、`Diamond`、`USDT`、Uniswap 池、预言机、循环、嵌套 `bytes[]`/`address[]`/`Tuple` ABI），直接将调用者内存切片的符号字节传入子帧 `calldata`，并将子帧 `RETURN` 切片原样写回父帧 `RETURNDATACOPY`，无需任何跨合约静态内联或协议公式硬编码；
   - **跨合约符号存储与回调符号化**：维护跨合约 `SymStorage`，对 `ForkDb` 具体常量槽零开销常量折叠，对受控 `callback_addr` 调用返回自由符号 `CallbackRetWord`；记录每条符号 `JUMPI`（`PathBranch`）与符号 `KECCAK256`（`MappingQuery`）。

### 5.2 `.lep` 双向 ICFG 引导的世代式分支取反与 `QF_ABV` 求解（`concolic/solver.rs` + `concolic/search.rs`）

1. **零垃圾初始具化**：利用 `bridge/abi_decompile.rs` 反编译出的 `FunctionAbi` 构造结构合法的初始具体 calldata（递归覆盖 `Bytes`/`Array`/`Tuple` 头尾偏移），执行首轮 `ConcolicInspector` 轨迹收集。
2. **精确双向 ICFG 引导分支选择**：预计算 `bridge::ExactIcfg` 上的无启发式精确跳步距离 $d_{\text{pre}}(\text{pc})$（至 `target_pcs`）与 $d_{\text{post}}(\text{pc})$（至 `{STOP, RETURN}`，排除 `REVERT`/`INVALID`）；每轮选取未取反前沿符号分支 $b_k$（优先严格降低 $d_{\text{pre}}$ 或 $d_{\text{post}}$，或位于 `REVERT` 前最后一个符号分支）。
3. **单一 `QF_ABV` 路径取反求解（`z3 -in -smt2`，回退 `yices-smt2`）**：
   - 将前缀分支合取与前沿取反条件 $\big(\bigwedge_{i<k} \text{dir}(b_i)\big) \land \neg \text{dir}(b_k)$（以及到达目标后的精确非退化断言，如 `target != 0 && target > 0x0a` 或 `sstore_new != sstore_old`）编码为字节级 `QF_ABV` 公式；
   - **链上真实映射接地**：对符号映射读 `SLOAD(keccak(key_sym || base_slot))`，将 `ForkDb` 观测到的真实非零链上键 $(k_i \mapsto v_i)$ 精确编码为 `ite(key_sym == k_1, v_1, ..., #x00..00)`，彻底杜绝无约束数组伪造不存在的余额；
   - **双路返回**：
     - **`Sat(model)`**：直接从字节数组 `cd_step` 提取字节级精确 `Vec<u8>` calldata、`msg.value` 与回调返回值表 `callback_returns` → 机械编译最小回调分派字节码 → 立即在真实 `revm 42` 重放并通过 `loom-fuzz-oracle`（$\varphi_{\text{econ}}$ 终态清算净值检验或 $\varphi_{\text{loom}}$ 23 族见证检验）返回 `SatConfirmed` + `loom-fuzz-poc@3`（可直接交付 `loom-fuzz replay` 与 `loom-fuzz exploit --fork`）；
     - **`Unsat(MinimalUnsatCore U)`**：调用 `(get-unsat-core)` 映射回规范 `loom-graph@1` `Guard` 节点 ID（`format_canonical_guard_id`），直接回传给 GPU 策略 $\pi_\theta$ 指导下一轮 CEGIS 骨架修复！

---

## 6. Core 2：GPU 神经骨架策略 $\pi_\theta$ 与零泄漏强化学习（`python/loom_synth/`）

### 6.1 置换等变 `.lep` 异构 Graphormer + LoRA 骨干（`model.py`）

- **`LepGraphEncoder`（异构 Graphormer + SwiGLU 投影器）**：
  - 消费 `bridge/graph_export.rs` 产出的 `ExportedGraph`：6 类节点（`Contract`, `Entry`, `Branch`, `SlotRoot`, `Guard`, `CallSite`）与 7 类边（`Contains`, `RawRead`, `RawWrite`, `GuardOf`, `CallbackSplitPre`, `CallbackSplitPost`, `InterContractCall`）；
  - **动态 CEGIS 残差注入**：上一轮及历史 `MinimalUnsatCore` 命中的 `Guard` 节点在节点特征中置位 `in_unsat_core` 与 `unsat_round_recency`，使图注意力在 $O(1)$ 跳内将矛盾守卫直接路由到对应的上游写者 `Entry` 与 `CallbackSite`；
  - 严格置换等变（仅用相对索引与代数特征，不编码原始以太坊地址），经 SwiGLU Cross-Attention 投影为 $M \in \{32, 64\}$ 个结构软 Token 拼接至骨干网络前缀。
- **骨干网络与文法掩码批解码**：
  - 默认 `Qwen/Qwen2.5-Coder-3B-Instruct`（可扩展至 7B）+ PEFT LoRA（$r=32, \alpha=64$）；
  - 在 GPU 上以 BF16/FP8 单批并行生成 $G = 8\text{–}16$ 条满足 `lambda_evm.ebnf` 文法掩码的 $\lambda_{\text{EVM}}$ 骨架，同一合约的多轮 CEGIS 精化直接复用静态 `.lep` 文本与结构软 Token 的 **KV-Cache 前缀**。

### 6.2 零泄漏两阶段训练：合成 SFT + 纯二值 GRPO（RLVR）

1. **Stage 1：程序化合成 `.lep → λ_EVM` 课程 SFT（`synth_data.py` + `train_sft.py`）**：
   - 程序化生成 10k–30k 覆盖多步状态机、经典重入、跨合约 RoR、AMM/预言机操控、代理/Diamond、权限控制与嵌套 ABI 的合约，经 `solc` → `loom-evm` → `loom-fuzz export-graph` 导出 `.lep` 图，全部经 Rust `loom-fuzz eval-cegis` 实测验证；
   - **CEGIS 修复轨迹合成**：对每条正例故意注入结构缺陷骨架（漏前置步、漏 `splice`、选错入口）运行 `eval-cegis` 获取真实 `MinimalUnsatCore`，构造 `(ExportedGraph, wrong_skeleton, MinimalUnsatCore) -> fixed_skeleton` 修复对，教会模型直接“读懂 SMT UNSAT Core 并定向修改骨架”。
2. **Stage 2：无标签隔离主网 `.lep` 纯 GRPO / RLVR（`train_grpo.py`）**：
   - 采集与 DeFiHackLabs **0% 重叠**（严格剔除全部 395 案例的受害地址、部署者、运行时 `codehash` 及 1 跳关联协议）的真实主网分叉合约拓扑；
   - 每条 prompt 在 GPU 上采样 $G = 8$ 条骨架，交由多核 Rust `loom-fuzz eval-cegis` 并发精确检验，采用**纯粹、零启发式、零 Reward Hacking 的二值可验证奖励**：
     $$R(\sigma_i) \;=\; \begin{cases} 1.0, & \text{SMT }\texttt{Sat}\text{ 且具体 }\texttt{revm} + \texttt{oracle}\text{ 确认 } (\texttt{sat\_confirmed}), \\ 0.0, & \text{otherwise } (\texttt{unsat} \mid \texttt{sat\_spurious} \mid \texttt{invalid}). \end{cases}$$
   - GRPO 组内相对优势 $\hat{A}_i = \frac{R(\sigma_i) - \bar{R}}{\text{std}(R) + \epsilon}$ 天然满足：**若某静态命中为假阳性（全组 8 条均不可满足，方差为 0），则梯度严格为 0，绝不污染策略权重！**
3. **Colab A100 / L4 训练预算**：
   - `3B BF16 + 4L Graphormer (r=32)`：Stage 1 SFT 在 L4-24GB 峰值显存 ~16.5 GB（6–8h，~30 CU）；Stage 2 GRPO 在 A100-40GB 峰值显存 ~28 GB（8–10h，~115 CU）；
   - `7B QLoRA/BF16 + 6L Graphormer`：Stage 1 在 A100-40GB（~24 GB），Stage 2 GRPO 在 A100-80GB（~58 GB）；
   - 完整的一键复现笔记本位于 `python/loom_synth/colab_train.ipynb`。

---

## 7. 规范跨模块 JSON 协议契约（Shared Wire Contract）

以下四个 JSON Schema 为 `crates/bridge`、`crates/cegis`、`crates/cli` 与 `python/loom_synth/` 的唯一共享接口，所有字段使用 `snake_case`。

### 7.1 `ExportedGraph`（`loom-fuzz export-graph` 输出）

```json
{
  "schema": "loom-graph@1",
  "fork_block": 17366979,
  "contracts": [
    {
      "id": 0,
      "address": "0x...",
      "codehash": "0x...",
      "role": "victim|proxy|impl|pool|token|oracle|auxiliary",
      "entries": [
        {
          "selector": "0x30e0789e",
          "signature": "optional_sig_or_null",
          "payable": false,
          "params": [{ "name": "p0", "ty": "address" }, { "name": "p1", "ty": "uint256" }],
          "compact_lep_ir": "fn 0x30e0789e(p0:address,p1:uint256) { guard ...; sstore ...; call@0 ... }",
          "branch_count": 2
        }
      ]
    }
  ],
  "nodes": [
    {
      "id": 0,
      "kind": "Contract|Entry|Branch|SlotRoot|Guard|CallSite",
      "contract": 0,
      "selector": "0x30e0789e",
      "pc": 1498,
      "guard_id": "c0_30e0789e_pc5da_0",
      "call_site": 0,
      "features": [0.0, 1.0, 0.5]
    }
  ],
  "edges": [
    {
      "src": 1,
      "dst": 3,
      "kind": "Contains|RawRead|RawWrite|GuardOf|CallbackSplitPre|CallbackSplitPost|InterContractCall"
    }
  ]
}
```

### 7.2 `GoalSpec` 与 `SkeletonProgram`（`LambdaEvmProgram`）

```json
{
  "goal": {
    "kind": "econ",
    "min_profit_wei": "10000000000000000"
  },
  "steps": [
    {
      "kind": "call",
      "contract": 1,
      "selector": "0x095ea7b3",
      "args": [{ "kind": "contract", "id": 0 }, { "kind": "hole", "name": "x0" }],
      "value": { "kind": "uint", "value": "0" }
    },
    {
      "kind": "splice",
      "contract": 0,
      "selector": "0x43a0d066",
      "call_site": 0,
      "args": [{ "kind": "hole", "name": "x1" }],
      "value": { "kind": "hole", "name": "v1" },
      "body": [
        {
          "kind": "call",
          "contract": 0,
          "selector": "0x2e1a7d4d",
          "args": [{ "kind": "hole", "name": "x2" }],
          "value": { "kind": "uint", "value": "0" }
        }
      ]
    },
    {
      "kind": "let",
      "name": "r0",
      "source": { "kind": "ret", "step": 0 }
    },
    {
      "kind": "warp",
      "delta": { "kind": "hole", "name": "dt0" }
    }
  ]
}
```

*(当使用形式化属性目标时，`goal` 为 `{"kind": "loom_hit", "contract": 0, "selector": "0x...", "target_pcs": [1498], "family": "access_control"}`；`let` 源亦可为 `{"kind": "log", "step": 0, "topic": "0x...", "idx": 1}`，`env_stmt` 亦可为 `{"kind": "roll", "delta": ...}`，`arg` 亦可为 `{"kind": "ref", "name": "r0"}` 或 `{"kind": "role", "role": "attacker|callback|zero"}` 或 `{"kind": "hex", "value": "0x..."}`。)*

### 7.3 `UnsatCore`（SMT 精确反例反馈）

```json
{
  "skeleton_id": "round2_g3",
  "guards": [
    {
      "step_idx": 1,
      "contract": 0,
      "selector": "0x43a0d066",
      "guard_pc": 2133,
      "guard_id": "c0_43a0d066_pc855_0",
      "expr": "sload(keccak(caller, 0x02)) >= arg0",
      "reason": "contradicts initial fork storage slot 0x... == 0"
    }
  ]
}
```

### 7.4 GPU 服务 `POST /propose` 与 Rust 批验证器 `loom-fuzz eval-cegis`

- **GPU 推理接口 `POST /propose`**（`python/loom_synth/server.py`）：
  - Request: `{"graph": ExportedGraph, "goal": GoalSpec, "unsat_history": [UnsatCore], "batch_g": 8, "temperature": 0.7}`
  - Response: `{"skeletons": [SkeletonProgram], "logprobs": [float], "latency_ms": float}`
- **Rust 精确验证器 `loom-fuzz eval-cegis`**（批量 JSONL stdin $\to$ stdout，供 CEGIS 主循环与 GRPO 训练共用）：
  - Input line: `{"id": "s0", "skeleton": SkeletonProgram, "goal": GoalSpec}`
  - Output line:
    ```json
    {
      "id": "s0",
      "verdict": "sat_confirmed|sat_spurious|unsat|invalid",
      "reward": 1.0,
      "unsat_core": null,
      "econ_delta_wei": "1250000000000000000",
      "poc": { "...": "loom-fuzz-poc@2" },
      "smt_ms": 18.4,
      "revm_ms": 2.1
    }
    ```

---

## 8. 干净的 5-Crate + GPU 工程目录与演进路径

`v0.3` 彻底删除旧版启发式搜索引擎 `crates/engine/`，工作区保持极简正交结构：

| 模块 | 路径 | 职责 |
|---|---|---|
| `loom-fuzz-bridge` | `crates/bridge/` | 进程内直连 `loom-evm` 零内存 `.lep`：`operator.rs`（分段算子与 `pre`/`post` 回调裂解）、`topology.rs`（自动链上协议拓扑闭合）、`graph_export.rs`（`ExportedGraph` 导出）、`abi_decompile.rs`（0% `SigDb` 静态 ABI 反编译）、`callgraph.rs`、`raw_dep.rs`、`detect.rs`、`loader.rs`。 |
| `loom-fuzz-cegis` | `crates/cegis/` *(替代旧 `crates/engine/`)* | Core 1 精确符号内核：`calculus.rs`（$\lambda_{\text{EVM}}$ AST/校验）、`concolic/{sym,inspector,solver,search}.rs`（`revm 42` 内 1-to-1 字节级影子符号执行、`.lep` 双向 ICFG 引导世代式分支取反与 `QF_ABV` `z3`/`yices-smt2` 路径求解 + 最小 UNSAT Core 提取）、`vm/`（`ForkDb` + `revm 42` 具体验证、SMT 回调字节码具化与终态清算 $\Delta V_{\text{net}}$）、`cegis_loop.rs`（对接 GPU `/propose` 的 CEGIS 闭环与 `eval-cegis` 批验证器）。 |
| `loom-fuzz-oracle` | `crates/oracle/` | Fail-closed 三值判决引擎：`econ.rs` 终态清算锚定 $\varphi_{\text{econ}}$ 经济守恒破坏校验 + 23 族 $\varphi_{\text{loom}}$ 见证校验 + 确定性 `loom-fuzz-poc@3` 契约。 |
| `loom-fuzz-pocgen` | `crates/pocgen/` | 从确认的 `poc.json` / 闭合 $\lambda_{\text{EVM}}$ 机械合成零依赖 Foundry 工程（含任意深度 `splice` 回调状态机 `src/Attacker.sol` 与 `test/Profit.t.sol`）并运行 `forge test --fork` 绿灯终判。 |
| `loom-fuzz-cli` | `crates/cli/` | 统一 CLI：`run`（GPU Neural CEGIS 闭环）、`export-graph`（导出 `ExportedGraph`）、`eval-cegis`（批量精确 SMT+`revm` 验证器，直接服务 GRPO 训练）、`replay`（100% 确定性独立重放）、`exploit`（Foundry PoC 合成与 `forge test`）。 |
| `loom-synth` *(GPU)* | `python/loom_synth/` | Core 2 GPU 神经骨架策略：`lambda_evm.ebnf` + `grammar.py`、`model.py`（`.lep` Graphormer + 3B–7B LoRA）、`server.py`（`POST /propose`）、`synth_data.py`、`train_sft.py`、`train_grpo.py`、`colab_train.ipynb`。 |
