# Qwen3-Embedding 检索基线

本项目实现 G-Reasoner 原文非结构化基线中的第三种检索方法：
`Qwen3-Emb (8B)`。它复用 BM25 已冻结的 40 个公司-季度语料库、1,200 道问题、
Top-10 深度和后续回答模型，只替换检索器。

## 核心流程

```text
冻结的 search_text 文本块 -> Qwen3-Embedding-8B 文档向量
问题 + 金融检索指令       -> Qwen3-Embedding-8B 问题向量
L2 归一化向量点积         -> 每题 Top-10 证据
Top-10 + 问题             -> gpt-4o-mini-2024-07-18 统一回答模型
```

Qwen3-Embedding 与 ColBERTv2 不同：前者为每个问题或文本块生成一个稠密向量，
后者保留 token 级多向量并使用 MaxSim。两个索引不可混用。

## 目录

```text
Qwen3Embedding/
├─ config.yaml
├─ requirements.txt
├─ scripts/
│  ├─ 00_check_environment.py
│  ├─ 01_validate_inputs.py
│  ├─ 02_encode_corpora_and_queries.py
│  ├─ 03_retrieve_qwen3.py
│  ├─ 04_run_answer_llm.py
│  ├─ 05_run_openai_direct.py
│  ├─ 05_evaluate.py
│  └─ 06_audit_results.py
├─ src/qwen3_embedding_baseline/
└─ tests/
```

## 公平比较约束

- 直接读取 BM25 的 `01_corpus`，不重新切块，不使用 ColBERT 的内部 passage。
- 每个问题只能检索同公司、同信息季度的文本块。
- 文档只输入 `search_text`；问题添加固定且公开的英文检索指令。
- 模型仓库固定到 `1d8ad4ca9b3dd8059ad90a75d4983776a23d44af`，避免版本漂移。
- 文档向量和问题向量均 L2 归一化，以点积实现余弦相似度。
- 不使用答案标签微调检索器；预测前文件禁止出现 gold/label/evidence 字段。
- Top-K 固定为 10；回答模型与其他基线保持一致。

## 当前机器限制

当前电脑约 16 GB 内存且没有 NVIDIA CUDA GPU。官方 BF16 权重约 15.2 GB，
再加运行时内存后不适合在本机执行原版 8B 编码。代码会在下载模型前检查 CUDA，
避免误下载或把电脑拖入内存交换。原版基线应在 GPU 服务器或云 GPU 上执行；
0.6B/4B 或量化版只能作为代理实验，不能冒充论文的 8B 基线。

## 运行顺序

本机可先完成环境检查、输入审计和单元测试：

```powershell
python scripts\00_check_environment.py --config config.yaml
python scripts\01_validate_inputs.py --config config.yaml
pytest -q
```

具备 CUDA GPU 后，先做 Apple FY2025 Q2 小样本：

```powershell
python scripts\02_encode_corpora_and_queries.py --config config.yaml --company Apple --quarter FY2025_Q2
python scripts\03_retrieve_qwen3.py --config config.yaml --company Apple --quarter FY2025_Q2
python scripts\04_run_answer_llm.py --config config.yaml --company Apple --quarter FY2025_Q2 --build-prompts-only
```

确认后运行全部 40 个公司-季度：

```powershell
python scripts\02_encode_corpora_and_queries.py --config config.yaml
python scripts\03_retrieve_qwen3.py --config config.yaml
python scripts\04_run_answer_llm.py --config config.yaml --build-prompts-only
python scripts\05_run_openai_direct.py --config config.yaml --limit 1
python scripts\05_run_openai_direct.py --config config.yaml
python scripts\05_evaluate.py --config config.yaml
python scripts\06_audit_results.py --config config.yaml
```

回答阶段固定使用与其他基线相同的 `gpt-4o-mini-2024-07-18`、温度 0、
严格 JSON Schema、`store=false`，并通过 checkpoint 支持断点续跑。数值题成功标准为
方向相对上季度一致且相对误差不超过 10%。

## 本地 0.6B 代理试验

`config_0.6b.yaml`使用官方 Qwen3-Embedding-0.6B 在 CPU 上运行，并将结果写入
独立的`Qwen3Embedding06B`输出目录。它仅用于验证完整流程和形成一个
额外的小模型对照，不等同于论文 Table 2 的 Qwen3-Emb (8B)。
