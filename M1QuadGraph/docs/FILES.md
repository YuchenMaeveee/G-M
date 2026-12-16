# 阶段和文件 / Stages and files

| Stage | 作用 / Purpose | 核心代码 / Core module | 输出 / Output |
|---|---|---|---|
| 00 | 环境、输入哈希 / Environment and input hashes | environment.py | 00_config/environment.json |
| 01 | 图和问题校验 / Graph/question validation | validation.py | 01_inputs/questions.jsonl, input_validation.json |
| 02 | 指标单位、事件元数据、目标 / Metadata and targets | indexing.py, normalization.py | 02_indexes/{company}/{quarter}/, question_targets.jsonl |
| 03 | 候选子图检索、证据角色 / Search and evidence roles | candidate_search.py, retrieval.py, evidence_roles.py | 03_retrieval/retrieval_results.jsonl |
| 04 | 原文引用、上下文预算、输出 schema / Prompt construction | prompts.py, numeric.py, events.py | 04_prompts/prompts.jsonl, prompt_evidence_audit.jsonl |
| 05 | 请求模型、断点、解析和算术 / Requests, resume, parsing and arithmetic | prediction.py, response_schema.py | 05_predictions/direct_checkpoint.jsonl, parsed_predictions.jsonl |
| 06 | 数值与事件指标 / Numeric and event metrics | evaluation.py, metrics.py | 06_evaluation/summary.json, per_question_results.csv |
| 07 | 完整性、证据时间、引用和响应复核 / Integrity audit | audit.py | 07_logs/audit_report.json |

## 检查某一道题 / Review a case

所有文件使用 `sample_id` 关联，包含公司、源季度和规范化问题的哈希。不同公司重复使用 Q01 等 question_id 不会导致冲突。

Join files by `sample_id`, not question_id alone.

1. `results/predictions.jsonl`: answer, rationale, confidence, diagnostics, evidence_ids.
2. `results/prompts.jsonl`: same sample_id; `messages` contains the actual evidence text and selected graph edges; `citation_map` maps E1 etc. to graph node IDs, timestamps and sources.
3. `results/responses.jsonl`: original response text, model payload, arithmetic trace, usage, response/request IDs and recorded validation flags.
4. `results/per_question_results.csv`: prediction, gold label, prior value and per-question errors.
5. `data/graphs/{company}/{quarter}/`: use node IDs to find the original node, edge, attribute or event rows.

`data/questions/.../model_input/` 是预测可访问字段。`evaluation/` 包含 gold、prior_value 等评估专用字段，仅 06 评分读取。用于预测的历史参考值来自图证据，不来自 evaluation 中的 prior_value。

Model-input question files and evaluation labels are separated. Historical numeric references for prediction come from graph evidence, not the evaluation prior_value.

保存结果和新运行输出分开：`results/` 保存已完成实验；新运行写入 `outputs/run/`；离线重算保存结果写入 `outputs/recorded_evaluation/`。二者不是不同算法版本。

Saved results are read-only inputs to reproduction. Newly generated outputs are stored separately; both use the same final implementation.

完整候选子图保存在 `results/retrievals.jsonl`，可按 sample_id 检查全部检索节点、证据角色、种子与关系。

The full retrieved subgraphs, seed nodes, evidence roles and graph edges are available in `results/retrievals.jsonl`.
