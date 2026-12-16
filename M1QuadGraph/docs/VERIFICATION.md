# 验证报告 / Verification report

验证环境：Windows，Python 3.12.4；独立安装 requirements.txt 后 pip check 通过。

Verified on Windows / Python 3.12.4 in an independently installed environment; pip check passed.

| 检查 / Check | 结果 / Result |
|---|---|
| 离线测试 / Offline tests | 32 passed |
| 图快照 / Graph snapshots | 40 validated |
| 输入文件 / Input files | 600 SHA256-verified files; labels excluded from 00–04 |
| 重建子图 / Rebuilt subgraphs | 1200; identical seeds, nodes, order, scores, roles and edges |
| 重建提示词 / Rebuilt prompts | 1200; identical model messages and schema bodies |
| 原始响应解析 / Original response parsing | 1200; all final answers unchanged |
| 统一 runner 离线重放 / Unified runner offline replay | 600 numeric + 600 event; identical metrics; resume selected 0 pending |
| 结果完整性 / Saved results integrity | Predictions, original prompts, summary and per-question CSV retain original SHA256 |
| 审计 / Audit | PASS_WITH_WARNINGS; 117 diagnostic warnings retained |
| 本次整理产生的模型请求 / New model requests during preparation | 0 |

重放测试使用保存的真实响应作为模拟客户端输出，并禁止网络连接；没有重新请求模型。测试覆盖同一个 05 入口同时处理两类题目、计算数值答案、保存 usage、续跑、无效响应补跑和保留诊断警告。

The replay uses saved real responses through a mocked client with network connections blocked. It exercises the unified numeric/event runner, arithmetic, usage accounting, resume, bounded retries and non-mutating diagnostics. It is not a new API experiment.

`results/reproduction_checks.json`、`integration_checks.json` 和 `audit_report.json` 保存机器可读验证结果。

`results/retrievals.jsonl` 是从相同输入图离线重建并逐题对照的完整子图。文件中的来源定位改为工程内路径；种子、候选节点、关系、分数、目标对齐和实际模型输入保持一致。保存的原始请求和响应保留当时的运行标识，用于溯源，代码没有历史版本分支。

The subgraph artifact is deterministically reconstructed and compared question by question. Source locations are portable; graph selection, scores, alignment and model inputs are unchanged. Original requests/responses retain their recorded identifiers for provenance, without selectable historical code branches.

时间审计只保证数据声明的可用时间符合截止日期；规则角色不等于验证后的事实蕴含。117 条原有警告没有被当作解析失败，也没有据此修改或删除答案。

Timestamp checks concern declared availability, and rule-inferred roles are not verified entailment. The 117 original warnings remain visible and never alter or exclude answers.
