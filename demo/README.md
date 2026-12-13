# openJiuwen (`agent-core`) 双范式 RSI Demo：Harness² vs Co-RSI

本目录基于同一个 **`openjiuwen` (`agent-core`) 智能体**（继承 `BaseAgent` + 挂载 `AgentRail`）和同一套**业务任务**（跨多文件项目预算与排期对账备忘录），并排实现两种自演进思路，方便直接对照代码结构、运行机制与适用场景：

- **[`harness2_approach/`](harness2_approach/README.md)**：Google **Harness²** 思路（无标准答案、任务时双层递归：`Propose → Probe → Compose` + 跨任务 `EXPERIENCE.md` 改进库）。
- **[`corsi_approach/`](corsi_approach/README.md)**：**Co-RSI** 思路（受管底座、声明式 `Recipe`、六阶段算子、`Scope` 强拦截、`Train / Val / Test` 三分隔离与独立盲审）。

---

## 目录结构

```text
demo/
├── common/                          # 共享的 openJiuwen (agent-core) 智能体与初始 8 组件 Harness
│   ├── agent.py                     # ReconciliationAgent(BaseAgent)：从候选目录热加载全部组件
│   ├── rails.py                     # SkillLoaderRail & GuardrailAuditRail (AgentRail)
│   ├── llm.py                       # 离线确定性推理 / 真实 openJiuwen Model 统一切换层
│   ├── tasks.py                     # 5 道跨文件预算对账任务（Train 2 / Val 2 / Test 1）
│   └── seed_harness/                # 初始 8 组件 Harness（prompts/guardrails/skills/tools/scripts/memory/sub_agents/agent.yaml）
├── harness2_approach/               # 思路一：Google Harness² 双层递归实现
│   ├── editor.py                    # 双轨提案（Invariant + Domain）、无真值行为对比与合成
│   ├── library_store.py             # 第二层递归：持久化改进库（已采纳组件 + EXPERIENCE.md）
│   ├── engine.py                    # 任务级递归（支持 parallel / sequential 与预算 k）
│   └── run_demo.py                  # 一键运行入口
├── corsi_approach/                  # 思路二：Co-RSI 受管平台接入实现
│   ├── target.py                    # 继承 corsi SnapshotTarget 桥接 openJiuwen 智能体
│   ├── benchmark.py                 # 实现 Co-RSI Benchmark 契约与防泄漏 public_feedback
│   ├── worker_model.py              # 离线确定性优化 Worker 替身
│   ├── recipe.yaml                  # 离线开箱可跑的完整 Co-RSI Recipe
│   ├── recipe.llm.yaml              # 对接真实 OpenAI-compatible 模型的 Recipe 模板
│   └── run_demo.py                  # 调用真实 corsi Kernel 与 Test 盲审的一键运行入口
├── compare_experiment.py            # 统一横向对比实验（Base vs Harness² Online/Zero-Probe vs Co-RSI）
└── test_comparison.py               # 自动化 pytest 验证套件（分数、泛化、经验库复用、Scope、幂等续跑）
```

---

## 快速体验（无需 API Key，开箱即跑）

从仓库根目录执行：

### 1. 运行 Google Harness² 思路
```bash
uv run --no-sync python -m demo.harness2_approach.run_demo --mode offline --k 1 --recursion parallel
```
观察重点：
- **Task 1（冷启动）**：不看标准答案，通过 `Reference → 双轨 Propose（Invariant 护栏 + Domain 对账技能）→ Probe 对比 → Compose 合成` 自动修复缺漏，并将有效组件与 `EXPERIENCE.md` 写入 `local_runs/demo_harness2/improvement_library/`。
- **Task 2（跨任务复用）**：依然从干净的 `seed_harness` 起步，但直接检索并复用 Task 1 沉淀的改进库经验，验证第二层 Harnessing-level 递归。

### 2. 运行 Co-RSI 思路（Python API 或官方 CLI 均可）
```bash
# 方式 A：通过 Demo 脚本一键执行演进 + 独立 Test 盲审
uv run --no-sync python -m demo.corsi_approach.run_demo --mode offline --clean

# 方式 B：直接通过 Co-RSI 官方 CLI 运行同一份 Recipe
uv run --no-sync corsi run --recipe demo/corsi_approach/recipe.yaml --output local_runs/demo_corsi_cli --audit-final
uv run --no-sync corsi report --output local_runs/demo_corsi_cli
```
观察重点：
- `SnapshotStore` 自动管理候选版本快照，`Scope` 严格保护 `agent.yaml` 只读不可改。
- `Train`（2 题）仅提供脱敏的 `public_feedback` 供优化，`Val`（2 题）由 `SimpleHillclimbGate` 裁决晋升，独立 `Test`（1 题）全程隔离，仅在晋升结束后执行最终盲审。

### 3. 一键运行统一横向对比实验 & 自动化 pytest 验证
```bash
# 运行 4 组同条件对照（Base / Harness² Online / Harness² Zero-Probe / Co-RSI），输出对照表及 JSON/MD 报告
uv run --no-sync python -m demo.compare_experiment --mode offline --k 1 --output local_runs/demo_compare

# 运行全套自动化验证断言（含无真值提分、经验库复用、Scope 拦截篡改、断点续跑幂等、推理开销对照）
uv run --no-sync pytest -v demo/test_comparison.py
```

---

## 切换真实大模型运行

配置 OpenAI-compatible 环境变量后即可切换真实 `openjiuwen.core.foundation.llm.Model`：

```bash
export OPENAI_API_KEY="sk-..."
export OPENAI_BASE_URL="https://api.openai.com/v1"
export MODEL_NAME="gpt-4o-mini"

# Harness² 真实模型模式
uv run --no-sync python -m demo.harness2_approach.run_demo --mode llm --k 1

# Co-RSI 真实模型模式（修改 demo/corsi_approach/recipe.llm.yaml 中的 api_base/model 后运行）
uv run --no-sync python -m demo.corsi_approach.run_demo --mode llm --clean
```

---

## 两种思路核心对照

| 对比维度 | Harness² 思路（`demo/harness2_approach`） | Co-RSI 思路（`demo/corsi_approach`） |
| :--- | :--- | :--- |
| **是否需要标准答案** | **不需要**（依赖同一任务上的行为对比证据） | **需要评测协议**（支持 `Train / Val / Test` 严格隔离） |
| **演化触发时机** | 测试时 / 任务到达时在线递归（`k` 控制宽/深度） | 离线/跨轮受管迭代，晋升后再发布静态版本 |
| **跨任务演进机制** | 每次从基线 `H_0` 起步，从 `EXPERIENCE.md` 改进库按需复用 | 维护不可变版本谱系，由 `Select` 选父本、`Gate` 控回归 |
| **工程治理能力** | 轻量自主编排（需自行补齐沙箱、Dry-Run 与预算熔断） | 原生受管底座（Scope 硬校验、双口径计量、归档恢复、CLI/Web 视图） |
