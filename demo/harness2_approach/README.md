# 思路一：Google Harness² 双层递归实现（基于 `openjiuwen`）

本目录演示如何在 `openjiuwen`（`agent-core`）智能体上落地 Google Harness²（arXiv:2610.14224）的两层递归机制：

1. **任务级递归（`engine.py` + `editor.py`）**
   - **完全无 Ground-Truth 反馈**：引擎只接收 `task.public_payload()`。
   - **双轨作用域提案（`Propose`）**：基于 Reference Run 轨迹，分别生成 **Invariant 候选**（改 `guardrails/policy.yaml`、`tools/guidance.md`、`scripts/verify.py`）和 **Domain 候选**（改 `skills/reconcile/SKILL.md`、`memory/notes.md`），避免把所有规则堆进 `prompts/system.md`。
   - **行为对比（`Probe`）**：同条件重跑候选，记录可观测行为差异（读取源数量、暴露跨表差异项数、校验脚本通过状态、章节完整度）。
   - **证据合成（`Compose`）**：只合并有具体观测证据支撑的改动；支持 `--k > 1` 的 `parallel` 横向探索或 `sequential` 纵向链式迭代。
2. **Harnessing 级递归（`library_store.py`）**
   - 任务结束后将采纳的组件与证据化的 `EXPERIENCE.md` 写入 `improvement_library/` 并建立索引。
   - 下一道新任务仍从干净的 `seed_harness` 起步，按需检索并复用历史经验库，避免单题过拟合。

## 运行命令

```bash
# 默认离线模式（k=1 并行，连续跑 2 个开放任务观察跨任务经验复用）
uv run --no-sync python -m demo.harness2_approach.run_demo --mode offline --k 1 --recursion parallel

# 体验 k=2 链式纵向递归
uv run --no-sync python -m demo.harness2_approach.run_demo --mode offline --k 2 --recursion sequential
```
