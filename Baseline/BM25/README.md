# BM25 检索基线

本项目实现一个严格的非图检索基线：在每个“公司—信息季度”的历史财报、ECC 和新闻文本块中运行 BM25，并为每道问题生成 Top-K 证据和统一 Prompt。最终回答模型尚未确定，所有检索结果都与具体 LLM 解耦。

## 目录

```text
BM25/
├─ config.yaml
├─ requirements.txt
├─ scripts/
│  ├─ 01_build_corpus.py
│  ├─ 02_build_bm25_indexes.py
│  ├─ 03_retrieve_bm25.py
│  ├─ 04_run_answer_llm.py
│  ├─ 05_evaluate.py
│  └─ 06_audit_results.py
├─ src/bm25_baseline/
│  ├─ common.py
│  ├─ corpus.py
│  ├─ retrieval.py
│  ├─ generation.py
│  ├─ evaluation.py
│  └─ audit.py
└─ tests/
```

输入保持在 `D:/G-M`，运行结果默认写入：

```text
D:/G-M/outputs/Baselines/BM25
```

## PyCharm 配置

1. 在 PyCharm 中展开 `BM25`。
2. 使用项目现有 `.venv`，或者为本目录新建 Python 3.11/3.12 环境。
3. 在 PyCharm Terminal 中执行：

```powershell
cd C:\Users\MYC\PycharmProjects\pythonProject3\BM25
python -m pip install -r requirements.txt
```

4. 当前只需运行到 Prompt 构建。确定最终回答模型后，再配置 `config.yaml` 的 `model` 部分并运行正式生成。

## 执行顺序

先只做 Apple FY2025 Q2 工程试运行：

```powershell
python scripts\01_build_corpus.py --config config.yaml --company Apple --quarter FY2025_Q2
python scripts\02_build_bm25_indexes.py --config config.yaml --company Apple --quarter FY2025_Q2
python scripts\03_retrieve_bm25.py --config config.yaml --company Apple --quarter FY2025_Q2
python scripts\04_run_answer_llm.py --config config.yaml --company Apple --quarter FY2025_Q2 --build-prompts-only
```

确认最终回答模型并完成相应配置后，正式生成命令为：

```powershell
python scripts\04_run_answer_llm.py --config config.yaml --company Apple --quarter FY2025_Q2
```

全量运行：

```powershell
python scripts\01_build_corpus.py --config config.yaml
python scripts\02_build_bm25_indexes.py --config config.yaml
python scripts\03_retrieve_bm25.py --config config.yaml
python scripts\04_run_answer_llm.py --config config.yaml --build-prompts-only
python scripts\backfill_prior_values.py --config config.yaml
python scripts\backfill_prior_values.py --config config.yaml --apply
python scripts\05_evaluate.py --config config.yaml
python scripts\06_audit_results.py --config config.yaml
```

在回答模型确定前，只运行第四步的 `--build-prompts-only` 模式；第五、六步等待预测文件生成后再运行。

## 防止未来信息泄漏

- 检索语料仅来自 `outputs/<Company>_QuadGraph/<Quarter>/04_统一文档层/extraction_units.jsonl`。
- 问题仅来自 `model_input/questions_30_en.jsonl`。
- `evaluation/questions_labels_sources_30.jsonl` 只由第五步读取。
- 时间过滤使用图的 `graph_as_of`，而不是问题的未来目标日期 `as_of_date`。
- 日期型 `graph_as_of` 按当天 23:59:59 处理，避免错误删除披露日当天材料。
- BM25、Prompt 和预测文件中禁止出现 `gold`、`label` 或未来证据字段。

## 数值题评价标准

- `backfill_prior_values.py` 先以 dry-run 检查缺失的 `prior_value`，添加 `--apply` 后才会备份并写入标签。
- 数值题只有在“相对上季度的方向一致”且“相对误差不超过 10%”时才算成功。
- 10% 阈值包含边界，可在 `config.yaml` 的 `evaluation.numeric_relative_error_threshold` 中固定。
- 缺失或无法解析的预测计为失败，不从总题数分母中删除。
- MAE、RMSE、MAPE 和 sMAPE 仅保留为诊断指标；主指标为 `joint_success_rate`。

## 测试

```powershell
python -m pytest -q
```

