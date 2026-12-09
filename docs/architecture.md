# `loom-fuzz` 架构说明（`v0.3` Neural CEGIS）

`loom-fuzz` 是直接构建在 **[loom-evm](https://github.com/LoomSec/loom-evm)**（零内存闭合 `.lep` 进程内 Rust 依赖）之上的 **GPU-Native Neural CEGIS（反例引导归纳合成）** EVM 漏洞验证与 Foundry PoC 合成系统。

核心原则：**零启发式、两个数学正交核心、一个 CEGIS 闭环**——
- **Core 1（精确 `.lep → QF_ABV` 符号展开与 SMT 内核，`crates/cegis`）**：将离散控制骨架 $\sigma \in \lambda_{\text{EVM}}$ 沿自动闭合的多合约 `.lep` 方程精确展开为单个 `QF_ABV` 公式（外部回调返回值自由符号化，DEX/池子行为直接来自其自身 `.lep`），由单一精确 SMT 求解器（`yices-smt2` / `z3`）产出 `Sat(x*, r*)` 或精确最小不可满足核 `MinimalUnsatCore`；
- **Core 2（GPU 神经骨架策略 $\pi_\theta$，`python/loom_synth/`）**：置换等变 `.lep` 异构 Graphormer + 3B–7B Code/Reasoning LoRA 骨干，在 GPU 上按 `lambda_evm.ebnf` 文法掩码批解码 $G=8\text{–}16$ 条骨架，根据历史 UNSAT Core 迭代修复，经由合成 SFT + 纯二值 GRPO（RLVR，以精确 Rust `eval-cegis` 为零幻觉验证器）训练。

完整数学公式、EBNF 语法与共享 JSON 协议契约详见 **[`docs/neural-cegis.md`](neural-cegis.md)**。

---

## 1. 5-Crate Rust + GPU 模块边界

`v0.3` 删除旧版多阶段启发式搜索引擎 `crates/engine/`，全系统保持极简正交结构：

| 模块 | 路径 | 核心职责 |
|---|---|---|
| `loom-fuzz-bridge` | [`crates/bridge/`](../crates/bridge/) | 进程内直连 `loom-evm` 零内存闭合 `.lep`：`operator.rs`（提取分段符号算子 `BranchOperator` 与基于 `ep::graph::views::before` 的非交换 `pre`/`post` 回调裂解）、`topology.rs`（自动链上协议拓扑闭合，支持 EIP-1967/OZ/Beacon/Diamond、存储/日志关联协议与按 `codehash` 去重编译）、`graph_export.rs`（导出异构 `ExportedGraph` JSON）、`abi_decompile.rs`（0% `SigDb` 纯静态字节码 ABI 反编译）、`callgraph.rs`、`raw_dep.rs`、`detect.rs`、`loader.rs`。 |
| `loom-fuzz-cegis` | [`crates/cegis/`](../crates/cegis/) | Core 1 精确符号内核：`lambda.rs`（$\lambda_{\text{EVM}}$ AST 与校验）、`unroll.rs`（沿骨架 $\sigma$ 的 `.lep → QF_ABV` 精确符号展开与回调切分）、`smt.rs`（持久化增量 `yices-smt2`/`z3` 求解与 `:produce-unsat-cores` 最小核提取）、`materialize.rs`（从模型 $(x^*, r^*)$ 确定性物化 calldata 与最小回调分派字节码）、`vm/`（`ForkDb` + `revm 42` 具体验证执行器）、`client.rs`（对接 GPU `/propose` 的 CEGIS 闭环驱动）。 |
| `loom-fuzz-oracle` | [`crates/oracle/`](../crates/oracle/) | Fail-closed 三值判决引擎（`confirmed` / `unreachable` / `inconclusive`）：支持主网主目标**经济守恒破坏 $\varphi_{\text{econ}}$**（终态链上真实 DEX 清算净值 $\Delta V_{\text{net}} > \tau$，防空气币与闪电贷幻觉）及可选 23 族 **`loom-evm` 静态命中见证 $\varphi_{\text{loom}}$**，输出 100% 确定性 `loom-fuzz-poc@2`。 |
| `loom-fuzz-pocgen` | [`crates/pocgen/`](../crates/pocgen/) | 零外部依赖 Foundry 工程合成器：直接从确认 `poc.json` / 闭合 $\lambda_{\text{EVM}}$ 生成可读的 `src/Attacker.sol`（含任意深度 `splice` 回调状态机与精确分派表）、`test/PoC.t.sol` / `test/Profit.t.sol`、`foundry.toml` 与 `run.sh`，以 `forge test --fork` 绿灯作为最终可复现验证。 |
| `loom-fuzz-cli` | [`crates/cli/`](../crates/cli/) | 统一命令行编排：`run`（GPU Neural CEGIS 主闭环）、`export-graph`（导出 `ExportedGraph` JSON）、`eval-cegis`（批量 JSONL 精确 SMT+`revm` 验证器，直接服务 GRPO 训练）、`replay`（不经过求解/AI 层的 100% 确定性独立重放）、`exploit`（Foundry PoC 合成与 `forge test`）。 |
| `loom-synth` *(GPU)* | [`python/loom_synth/`](../python/loom_synth/) | Core 2 GPU 神经骨架策略与训练套件：`lambda_evm.ebnf` + `grammar.py`、`model.py`（`.lep` Graphormer + SwiGLU + 3B–7B LoRA）、`server.py`（`POST /propose` 批量解码与 KV-cache 前缀复用）、`synth_data.py`（零泄漏合成 `.lep → λ_EVM` 与 UNSAT 修复轨迹）、`train_sft.py`、`train_grpo.py`、`colab_train.ipynb`。 |

---

## 2. 端到端 Neural CEGIS 闭环管线

```
输入：(victim_address, fork_block) + 目标 φ (φ_econ 经济守恒破坏 | φ_loom 静态命中)
  │
  ▼  ① 自动拓扑闭合与算子提取（loom-fuzz-bridge，进程内调用 loom-evm）
     • topology.rs：代理/Beacon/Diamond + 存储/日志/PUSH20 关联协议自动发现与 .lep 编译
     • operator.rs：从零内存闭合 .lep 提取分段算子 Φ_e 与外部调用 pre/post 回调裂解点
     • abi_decompile.rs + graph_export.rs：导出精确 FunctionAbi 与异构 ExportedGraph JSON
  │
  ▼  ② Neural CEGIS 主循环（crates/cegis ↔ python/loom_synth GPU 服务）
     ┌─► [GPU Core 2: POST /propose]
     │     输入：ExportedGraph + GoalSpec + 历史 MinimalUnsatCore 列表
     │     输出：单批并行文法掩码解码 G = 8–16 条离散骨架 σ ∈ λ_EVM
     │           (call / splice / let ret|log / warp|roll，参数全用符号洞 ?x)
     │
     ├─► [Rust Core 1: crates/cegis 精确 .lep → QF_ABV 展开与 SMT]
     │     • 沿 σ 展开所有被调合约（含池子/预言机）自身的 .lep 方程与自由回调返回字 r_k
     │     • 单一增量 SMT (yices-smt2 / z3, :produce-unsat-cores true) 求解 Ψ_{σ,φ}(x, r)
     │     ├─ Unsat(MinimalUnsatCore U) ──► 将精确矛盾守卫子集 U 回注 GPU 策略 ──┘
     │     └─ Sat(model x*, r*)
     │          • materialize.rs：确定性生成 calldata (x*) 与最小回调分派字节码 (r*)
     │          • revm 42 + ForkDb 具体执行校验
     ▼
  ③ Fail-Closed 判决与确定性重放（loom-fuzz-oracle）
     • 检验 φ_econ（终态可执行清算净值 ΔV_net > 0）或 φ_loom（23 族具体证据）
     • 落盘 100% 确定性 loom-fuzz-poc@2（poc-*.json），loom-fuzz replay 独立验证一致
  │
  ▼  ④ Foundry PoC 合成与终判（loom-fuzz-pocgen）
     • 合成自包含 Attacker.sol + test/PoC.t.sol / test/Profit.t.sol
     • 运行 forge test --fork 绿灯输出最终可复现攻击 PoC
```

---

## 3. Fail-Closed 验证与确定性重放铁律

1. **绝不信任纯符号解**：SMT 返回 `Sat(x*, r*)` 后必须经过具体 `revm 42` 执行与 `loom-fuzz-oracle` 终判；若因任何底层抽象差异导致具体执行失败（`sat_spurious`），严禁标记为 `confirmed`。
2. **独立确定性重放**：`loom-fuzz replay` 完全独立于 GPU 模型服务与 SMT 求解器，直接从 `poc.json` 重建 `revm` 状态与部署并复核 verdict，保证 100% 可复现。
3. **零泄漏强化学习**：GRPO（RLVR）训练语料严格隔离 DeFiHackLabs 全部合约地址、部署者、运行时 `codehash` 与 1 跳关联协议，且奖励严格采用 `eval-cegis` 的二值可验证判决（`1.0` 仅当 `sat_confirmed`，其余 `0.0`）。
