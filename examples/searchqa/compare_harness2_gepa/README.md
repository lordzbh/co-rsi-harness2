# SearchQA smoke：Harness2 vs GEPA 公平对照

本目录在 Co-RSI 自带 SearchQA `profile: smoke`（`variant: skillopt-hard-f1`，Train 6 / Val 3 / Test 3）上，
对 **Harness2** 与 **GEPA（population）** 做同条件、同预算的配对对照，验证两仓融合正确性并产出量化对比。

## 运行命令

离线权威验收（replay，仅替换模型 I/O 为中性确定性本地桩，真实跑通两套编排器、scope、snapshot、grader、门禁选版、独立 Sealed Test 审计与报告）：

```bash
python examples/searchqa/compare_harness2_gepa/compare.py --mode replay --output-dir artifacts/compare_smoke --seed 0
```

真实大模型一键脚本（live，缺密钥/端点配置在发请求前立即报错退出，不消费付费 API）：

```bash
export OPENAI_API_KEY=... OPENAI_BASE_URL=... MODEL_NAME=... WORKER_MODEL_NAME=...
python examples/searchqa/compare_harness2_gepa/compare.py --mode live --output-dir artifacts/compare_live --seed 17
```

输出：`report.json`、`report.md`、`audit_summary.json`（含逐题结果、实际消耗明细、control=True 单列、拒绝/回退原因与偏差声明）。

## 公平口径

- **数据集**：`corsi/adapters/benchmark/searchqa/assets/smoke/{train,val,test}.jsonl`；总表 `examples/searchqa/smoke_data.jsonl`
  SHA-256（CRLF 归一化为 LF 后）= `4620a1d3af83e37a0e95b72bb89c869fa161a9346ded0cdb3f60f7c3f235d2ad`。不使用 ContractNLI。
- **同条件**：双臂从同一根快照复制到独立工作区，主对照仅允许编辑 `prompts/system.md`；同 Target/Worker 模型配置、超时、
  `repetitions=1`、`train_reference_feedback=false`；Val 仅做门禁选版，Test 仅在封存后评一次。
- **显式参数预算（不改 `corsi/kernel/evaluation/evaluator.py`）**：
  - Harness2：`max_tasks=2, k=1, stage_attempts=1, eval_every=1, consolidate_library=true`；
  - GEPA：`num_epochs=2`（2 步）与 `max_metric_calls=21`；
  - 两者实际消耗须 `<= 32` 次 Train+Val target eval 及 `<= 32` 次 Worker 请求，串行、零网络重试、共享同一 token/cost 上限。
- **事后审计（`budget.py`）**：从两臂归档 `evaluation_recorded`、报告 `planned` 与实际 Worker 请求记录（含 `control=True` 单列）核对真实消耗；
  任一臂超预算、改动 scope、数据哈希不匹配或账本不一致，拒绝生成胜负排名并置配对无效。
- **Sealed Test 次数**：未优化根版本双臂共享评一次（3 题）；各臂选定快照各自评一次（每臂 3 题，`run.audit` 等价于
  `corsi evaluate --config <eval.yaml> --from-run <run> --output <audit>`，不与 `corsi run --audit-final` 叠加重复评测；
  若选版等于根版本，复用根版本审计引用并显式标注）。每个冻结快照在 Sealed Test 上严格仅评一次。

## 相对 google-research/harness2@68688175 的显式偏差声明

逐条引用 `corsi/algorithm/harness2/README.md:127-137` 与 `:139-144`：

1. **GAP-004（README.md:133）**：不依赖多轮 Agentic CLI（OpenCode/Claude CLI）会话与按需 `grep`，改为 Co-RSI 单轮结构化算子 +
   受 `max_evidence_chars` 截断的有界证据/经验库上下文；长轨迹/大库/`k>1` 场景存在截断上限。
2. **GAP-006（README.md:134）**：`runtime.evaluate` 不支持按次调用覆写 `repetitions`/`seed`，在 `repetitions==1` 时以 k 次连发单题评测近似而非单次聚合报告。
3. **GAP-008（README.md:135）**：无独立于候选账本的控制面 LLM 通道，盲选与反思通过 `control=True` 尝试锚定基线并以 `no_change` 收口，
   归档中会多出 `control=True` 记录（计费与审计单列）。
4. **Sealed Test 刻意不对齐（README.md:136）**：官方 Harness2 的测试集流逐题在线适应与 Co-RSI S-05 Sealed Test 冻结单快照刻意不对齐，
   仅保留 Train 流 `online_base_score` / `online_adopted_score` 观测。本对照 Test 指标反映静态冻结快照的泛化能力，而非官方测试时在线适应上限。
5. **洁净室合理适配（README.md:139-144）**：洁净室提示词、`consolidate_library` 汇总与跨 layout 兼容属合理架构适配。

**本对照不宣称复现论文/官方仓库原表数值。** Test 仅 3 题（每题 33.3pp），仅作融合正确性与流程案例证据，不构成统计显著性结论。

## 文件

- `compare.py`：对照主脚本（replay / live、`--output-dir`、`--seed`）。
- `budget.py`：事后预算审计与公平性校验器（不改 evaluator.py）。
- `offline_model.py`：中性确定性本地模型桩，仅替换模型 I/O。
