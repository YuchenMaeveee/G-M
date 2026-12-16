# ColBERTv2 检索基线

本项目实现 G-Reasoner 原文非结构化 baseline 顺序中的第二个检索方法：
`ColBERTv2`。它与已经完成的 BM25 baseline 共用完全相同的 40 个公司—季度语料库、
1,200 道问题、Top-10 深度、Prompt 和后续回答模型，仅替换检索打分方法。

## 目录

```text
ColBERTv2/
├─ config.yaml
├─ requirements.txt
├─ scripts/
│  ├─ 01_prepare_collections.py
│  ├─ 02_encode_collections.py
│  ├─ 03_retrieve_colbertv2.py
│  ├─ 04_run_answer_llm.py
│  ├─ 05_evaluate.py
│  └─ 06_audit_results.py
├─ src/colbertv2_baseline/
│  ├─ common.py
│  ├─ collection.py
│  ├─ encoding.py
│  ├─ retrieval.py
│  ├─ generation.py
│  ├─ evaluation.py
│  └─ audit.py
└─ tests/
```

## 公平比较约束

- `01_prepare_collections.py`读取 BM25 已冻结的`01_corpus`，不会重新切块。
- 预测前文件禁止出现`gold`、`label`或未来证据字段。
- 每个问题只能访问对应公司、对应信息季度的集合。
- ColBERTv2 使用预训练检查点，不用本研究的答案标签微调。
- 检索采用 token-level late interaction 的 exact MaxSim，Top-K 固定为10。

## 运行顺序

先做 Apple FY2025 Q2 小规模验证：

```powershell
python scripts\01_prepare_collections.py --config config.yaml --company Apple --quarter FY2025_Q2
python scripts\02_encode_collections.py --config config.yaml --company Apple --quarter FY2025_Q2
python scripts\03_retrieve_colbertv2.py --config config.yaml --company Apple --quarter FY2025_Q2
python scripts\04_run_answer_llm.py --config config.yaml --company Apple --quarter FY2025_Q2 --build-prompts-only
```

确认后再运行40个公司—季度：

```powershell
python scripts\01_prepare_collections.py --config config.yaml
python scripts\02_encode_collections.py --config config.yaml
python scripts\03_retrieve_colbertv2.py --config config.yaml
python scripts\04_run_answer_llm.py --config config.yaml --build-prompts-only
```

回答模型和评价暂缓时，不运行`04_run_answer_llm.py`的正式生成模式、`05_evaluate.py`和
`06_audit_results.py`的最终审计。

## 说明

代码目录本身不包含虚拟环境、模型权重或实验输出。模型路径与运行环境确认后再配置。

