# loom-fuzz 架构说明

`loom-fuzz` 是直接构建在 **[loom-evm](https://github.com/LoomSec/loom-evm)**（进程内 Rust 依赖，`v0.20`）之上的形式化程序分析制导 EVM 漏洞见证与 Foundry PoC 合成引擎。

核心原则：**静态程序分析 → 确定性多核制导搜索与混合约束求解 → fail-closed 多族 oracle 三值判决 → 100% 确定性 `poc.json` 重放 → 自包含 `forge test` 漏洞验证**。无见证只降级不过滤，一切判决可独立重放。

---

## 1. 5-Crate 工作区（`v0.2.0` 当前实现）

| Crate | 路径 | 核心职责 |
|---|---|---|
| `loom-fuzz-bridge` | [`crates/bridge/`](../crates/bridge/) | 进程内直连 `loom-evm`：装载运行时字节码 hex、预编译 `.lep` shard 或多合约 `DeploymentManifest`；进程内运行全部 23 个内置 LoomQL 检测包（支持 `analyze_filtered` 懒预筛）；0% `SigDb` 依赖的纯静态字节码 ABI 文法反编译器（`abi_decompile.rs`）；跨合约调用图可达性闭合（`callgraph.rs`）；`ReducedProduct`（`TNum × Interval_256 × ModRange`）静态 UNSAT 剪枝与边界种子；`RawDepGraph`（`SlotRoot` 写后读依赖切片）；`term::eval` 具体求值器。 |
| `loom-fuzz-engine` | [`crates/engine/`](../crates/engine/) | 基于 `revm 42`（`CANCUN`）的高吞吐执行与搜索引擎：持久化 `BytecodeCache`、线程局部 `WorkerDb` + `Arc` CoW 快照、多级 `ForkDb`（L1/L2/磁盘缓存、负缓存、`-32029` 退避重试、上下文存储与日志挖掘、EIP-1967/OZ/Beacon/Diamond 代理实现解析）；`(code_addr, pc)` 索引的 `FastInspector`（**双向 ICFG Reach-then-Exit 李雅普诺夫势能**）、`TaintInspector`、`DiagnosticInspector`；通用符号返回值桩合成（`concolic_stub_runtime`）；精确映射域求逆；按需本地 Fork 前置条件合成（UniV2/V3/approve）；三级混合约束求解器（Stage A 代数/Hensel/Keccak256 → Stage B 污点坐标下降 → Stage C 增量 `QF_BV` SMT `yices-smt2`/`z3`）；Solidity `>=0.8` 精确位宽嵌套 ABI 变异器；多目标交错 UCB1 Bandit 调度器。 |
| `loom-fuzz-oracle` | [`crates/oracle/`](../crates/oracle/) | Fail-closed 三值判决引擎（`confirmed` / `unreachable` / `inconclusive`）：搜索期快速门控（`quick_check_with`）、全部 23 漏洞族具体检查器、精确 `(victim_code_addr, pc)` 调用帧对齐、revert 感知、`STATICCALL` 排除、非退化目标/载荷校验，以及确定性 `loom-fuzz-poc@2` / `loom-fuzz-report@2` 落盘契约。 |
| `loom-fuzz-pocgen` | [`crates/pocgen/`](../crates/pocgen/) | 零外部依赖的 Foundry 工程机械合成器（`test/PoC.t.sol` / `test/Profit.t.sol`、`src/Attacker.sol`、`foundry.toml`、`run.sh`），覆盖 L1 见证重放、L2 ERC20/ETH 价值影响、L3 多步状态攻击及 Fork 直连利润验证（自动处理 `vm.prank(caller, caller)` 与带认证的 `anvil --fork-header` 代理）。 |
| `loom-fuzz-cli` | [`crates/cli/`](../crates/cli/) | 薄 CLI 编排层（`run` / `replay` / `exploit` / `bench`），串联 `bridge` → `engine` → `oracle` → `pocgen`，支持实时流式写出 `poc-*.json`、多合约 `--manifest` 重放与 PoC 合成、以及真实 visited-PC 覆盖率报告。 |

---

## 2. 端到端闭环管线（`v0.2.0`）

```
输入：--code <hex> | --shard <.lep> | --manifest <deployment.json>
  │
  ▼  ① 静态桥梁（loom-fuzz-bridge，进程内调用 loom-evm）
     • 懒预筛 analyze_filtered（selector/family 过滤 + 跨合约调用图可达性闭合）
     • 纯静态 ABI 文法恢复（Tuple / Array / Bytes / 精确位宽）
     • 支配守卫提取 + ReducedProduct 静态 UNSAT 剪枝 + 边界种子
     • RawDepGraph（SlotRoot 读写依赖）+ 双向 ICFG 距离表（d_pre, d_post）
  │
  ▼  ② 制导搜索与混合求解（loom-fuzz-engine）
     • 多核 Worker 池 + 多目标 UCB1 Bandit 切片调度（--total-time-budget / --slice-ms）
     • 双向 ICFG Reach-then-Exit 两阶段势能 F：
         未到达：F = 1000 + d_pre + δ(b_pre)
         已到达但 revert：F = d_post + δ(b_post) ∈ [1e-3, 999.999]
         非 revert 确认见证：F = 0.0
     • 三级求解器阶梯：
         Stage A：ReducedProduct + Z/2^256Z Hensel 求逆 + Fork SLOAD 具化 + Keccak 映射求逆
         Stage B：TaintInspector 引导的污点词离散坐标/割线求根
         Stage C：增量 SMT-LIB2 QF_BV（yices-smt2 / z3，可选）
     • 按需辅助机制：RETURNDATA 污点追踪 + 通用返回值桩合成、UniV2/V3/approve 前置步合成
  │
  ▼  ③ 三值判决与确定性落盘（loom-fuzz-oracle）
     • 精确帧归属检查 + 23 族具体证据求值（fail-closed：无见证只降级不过滤）
     • 输出 loom-fuzz-poc@2（poc-*.json，含 deployments/steps/prestate）与 loom-fuzz-report@2
     • loom-fuzz replay 不经过搜索层，独立重建 revm 会话校验 verdict 100% 一致
  │
  ▼  ④ Foundry PoC 合成（loom-fuzz-pocgen）
     • L1（见证重放）→ L2（ERC20/ETH 资产缴获）→ L3（多步 Attacker.sol）/ Fork ProfitTest
     • forge test 绿灯作为最终可复现验证；不可机械合成时 fail-closed 诚实降级
```

---

## 3. 下一代架构演进（`v0.3` 路线图：DETM + OMNS）

面向**多步状态布置、跨合约协议组合、回调重入与只读重入（Read-Only Reentrancy）**，下一代 `loom-fuzz` 将在保持上述 5-crate 边界与确定性重放契约不变的前提下，引入两项原生建立在 `.lep` 闭式代数结构之上的核心升级：

1. **多合约拓扑输入**：无缝衔接 `loom-evm` 的协议拓扑发现（`loom topology`），自动展开代理/库/外部依赖与回调钩子为统一多合约 `.lep` 闭合体。
2. **DETM（半代数守卫流形上的缺陷能量传输）+ OMNS（算子流形神经求解器）**：
   - 将 `.lep` 入口建模为分段半代数算子半群，并对外部回调做**非交换裂解**（$\Phi_e = \Phi_e^{\text{post}} \circ \Phi_e^{\text{pre}}$），统一表达多步交易与单交易内重入/只读重入；
   - 通过**半群同态潜算子** + **庞特里亚金伴随反向控制**在低维潜空间做跨步信用分配与骨架排序，并在每次真实 `revm` `StateDiff` 后执行微秒级**零预训练在线秩-1 校准**；
   - 256 位精确 calldata 仍交由既有三级代数/SMT 求解器闭合，最终由 fail-closed Oracle（含经济净值目标）与 `forge test` 终判。

完整数学定义、算法闭环与分阶段验收里程碑详见 **[`docs/detm-omns.md`](detm-omns.md)**。

---

## 4. 历史注记（Legacy M0 / `.lst` 架构）

早期 M0 原型采用 7-crate 独立结构（`shard`/`xlayer`/`seed`/`fuzz`/`oracle`/`pocgen`/`cli`），通过子进程调用 `loom query` 或独立读取 `.lst` 文件运行，仅覆盖 3 个漏洞族并使用 `loom-fuzz-poc@1`。自 `v0.2.0` 起已全面迁移为上述 5-crate 进程内 `loom-evm` + `.lep` 架构；旧版 `.lst` 二进制契约保留在 [`docs/shard-format.md`](shard-format.md) 作为历史参考。
