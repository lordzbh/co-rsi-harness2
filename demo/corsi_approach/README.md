# 思路二：Co-RSI 受管演进实现（基于 `openjiuwen`）

本目录演示如何将同一个 `openjiuwen`（`agent-core`）智能体通过官方扩展契约接入 **Co-RSI** 平台：

1. **Target 桥接（`target.py`）**：[`OpenJiuwenReconciliationTarget`](target.py) 继承 `corsi.adapters.targets.base.SnapshotTarget`，自动从 Co-RSI `SnapshotStore` 实例化选中的候选快照并调用 `ReconciliationAgent`。
2. **Benchmark 协议（`benchmark.py`）**：[`ReconciliationBenchmark`](benchmark.py) 实现 `resolve_config / prepare / create / grade`，严格隔离 `public/tasks.json` 与 `private/rubrics.json`，划分 `Train / Val / Test`，只通过 `public_feedback` 传递不泄题的诊断线索。
3. **声明式配方（`recipe.yaml` / `recipe.llm.yaml`）**：绑定 6 类标准算子（`greedy_best`、`full_or_random_sampler`、`raw_passthrough`、`direct_llm_patch`、`resource_guard`、`simple_hillclimb_gate`）和 `Scope` 权限边界（`agent.yaml` 设为 `readonly`）。

## 运行命令

```bash
# 方式 1：Python 一键执行演进 + 独立 Test 盲审
uv run --no-sync python -m demo.corsi_approach.run_demo --mode offline --clean

# 方式 2：使用 Co-RSI 官方 CLI 预检、运行并查看报告
uv run --no-sync corsi doctor --recipe demo/corsi_approach/recipe.yaml --components
uv run --no-sync corsi run --recipe demo/corsi_approach/recipe.yaml --output local_runs/demo_corsi_cli --audit-final
uv run --no-sync corsi report --output local_runs/demo_corsi_cli
```
