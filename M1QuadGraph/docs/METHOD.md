# M1QuadGraph 方法 / Method

## 输入与输出 / Inputs and outputs

输入是已按公司和历史季度冻结的四层 QuadGraph，而不是原始 PDF。四层分别是文档层、实体/事件知识层、指标属性层和社区摘要层。题目给出预测对象、目标时间和所需单位。

Inputs are existing company-quarter QuadGraph snapshots: document, entity/event, numeric-attribute and community-summary layers. Questions specify the forecast proposition or metric, horizon and unit.

输出包括问题相关子图、引用的原文证据、预测值或事件真假、置信度、理由和诊断信息。

Outputs include the retrieved subgraph, quoted evidence, numeric or Boolean forecasts, confidence, rationale and diagnostic fields.

## 主流程 / Pipeline

```text
Frozen QuadGraph + question
          │
          ▼
01 Validate IDs, timestamps and safe question fields
          │
          ▼
02 Align target metric / event; normalize units; preserve provenance
          │
          ▼
03 TF-IDF seeds (Top 12) → two-hop expansion → target-aware evidence ordering
          │
          ▼
04 Evidence quotes + citation IDs + task-specific instructions/schema
          │
          ├─ Numeric: verified reference → up/down + positive magnitude
          │                                → deterministic signed arithmetic
          │
          └─ Event: observed stage → relevant support/blockers
                                           → future transition forecast
          │
          ▼
05 Structured response → parse/contract validation + diagnostic flags
          │
          ▼
06 Score against isolated evaluation labels → 07 Integrity audit
```

## 检索与对齐 / Retrieval and alignment

03 的候选检索使用字符 TF-IDF、预先确定的别名与层权重选择全局 Top12 种子，在历史可用图上扩展最多两跳，每个节点最多考虑 12 个邻居。目标对齐重新排列已有候选，不添加未来证据或人工指定答案。检索和对齐均不调用 LLM。

Candidate retrieval uses character TF-IDF with predefined aliases/layer weights, selects 12 global seeds and expands up to two graph hops with at most 12 neighbors per node. Target alignment reorders these candidates and classifies their roles; it does not add future evidence or answer labels. This stage is deterministic and does not call an LLM.

数值指标使用唯一 metric_id，防止现金与总投资、应计负债与总负债等相关但不同的指标互相替代。属性值统一单位，并保留原始单位、日期、来源行和原文证据。

Numeric targets use canonical metric IDs and explicit units, preserving raw values, reporting dates and source references. Related metrics cannot silently replace the target metric.

## 数值题 / Numeric forecasts

数值逻辑集中在 `numeric.py`。04 从严格匹配的结构化属性或明确标注日期/列/单位的原文表格中形成参考候选 R1、R2 等。无法可靠提取时，模型必须明确声明参考值为估计。

Stage 04 constructs reference candidates from exact-metric observations or unambiguous dated tables. When no verified reference is available, the model must explicitly provide an estimated reference and its assumptions.

05 的模型只返回参考 ID、up/down 和正的绝对变化量；程序使用 Decimal 运算计算最终值：

`prediction = reference + magnitude` for up; `prediction = reference − magnitude` for down.

模型不能另外提交一个不一致的最终值，不允许 flat 或以 null 放弃回答。有效的最终值可以为零或负数。异常幅度仅被标记，不被截断或替换。

The model selects a reference, up/down and a positive absolute magnitude. The program computes the final value. Flat changes and abstentions are disallowed; zero/negative final values can be valid. Scale anomalies are flagged without clipping forecasts.

## 事件题 / Event forecasts

事件逻辑集中在 `events.py`。04 提示模型先识别题目中的对象、地区、否定条件和目标时间，再从当前阶段推断目标阶段。准备、申请、测试、批准等可以提供间接支持；没有未来事件的直接确认不能单独作为 False 的理由。其他对象或其他地区的负面消息不能自动成为目标事件的反证。

The prompt binds the exact object, jurisdiction, qualifiers and forecast horizon. It asks the model to infer future transitions from observed stages and weigh relevant precursors/blockers. Missing future confirmation alone is not evidence of False; unrelated negative stories are not target-specific counter-evidence.

模型应按 probability_true ≥ 0.5 输出 True，否则 False，并令 confidence 表示所选答案的置信度。程序记录违反该约定的诊断警告，保留模型原始真假值、概率与置信度，不据此更改评估答案。

The requested decision rule is True when probability_true ≥ 0.5, with confidence equal to the selected answer's probability. Violations are diagnostic warnings; the program preserves the original answer, probability and confidence.

## 评估定义 / Metrics

令预测为 pᵢ，真实值为 yᵢ，历史基准为 bᵢ。

- MAE = mean(|pᵢ − yᵢ|).
- RMSE = sqrt(mean((pᵢ − yᵢ)²)).
- MAPE = mean(|pᵢ − yᵢ| / |yᵢ|), excluding yᵢ = 0. JSON stores a ratio; multiply by 100 for percent.
- Direction accuracy compares sign(pᵢ − bᵢ) with sign(yᵢ − bᵢ), including zero as a separate direction in scoring.
- Relative-error success requires |pᵢ − yᵢ| / |yᵢ| ≤ 0.10. If yᵢ = 0, only pᵢ = 0 succeeds.
- Joint success requires both direction and relative-error success.
- Accuracy = (TP + TN) / (TP + TN + FP + FN).
- Precision = TP / (TP + FP); Recall = TP / (TP + FN).
- F1 = 2 × Precision × Recall / (Precision + Recall).
- Brier = mean((probability_true − Boolean label)²).

分母保留全部题目。本工程要求 1200 个有效回答齐全再执行完整评分；诊断警告不删除样本。

Every question remains in the evaluation denominator. Diagnostic warnings never remove samples.

## 实验边界 / Scope

时间审计检查附带图数据和检索证据的声明可用时间，不等于能排除预训练模型记忆。规则推断的证据角色和事件阶段也不等于人工验证的事实蕴含。最终指标包含这些真实局限。

Timestamp auditing checks declared evidence availability; it cannot rule out pretrained-model knowledge. Heuristic evidence roles and event stages are not verified entailment. Reported results retain these limitations.

各集合的 `retrieval_settings.json` 固定保存预先声明的别名和权重；检索算法及 M1 规则统一，不根据题目答案调参。

Each collection stores its predefined aliases and weights in retrieval_settings.json. The search algorithm and M1 rules are shared across collections; they are not adjusted using answer labels.

重新请求模型仍可能得到不同回答；离线复现指对同一批保存回答重新解析、检查和评分。

New API requests can produce different forecasts. Offline reproduction reparses and scores the same saved responses.
