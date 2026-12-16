# M1QuadGraph

**完整实验工程 / Complete experiment project**

本工程从已有的四层金融图中检索问题相关子图，使用目标指标对齐、单位标准化和事件阶段推断完成金融预测。包含 10 家公司、4 个季度的图数据、1200 道题、最终预测、原始模型响应、证据及评估代码。

The project retrieves question-specific subgraphs from four-layer financial graphs, aligns evidence with the forecast target, and predicts numeric values or future events. All 40 graph snapshots, 1200 questions, final predictions, original responses and evaluation labels are included.

工程只有一套最终实现。数值题和事件题是同一流程的两种任务，由题目类型自动分派；不需要切换历史版本或导入其他工程。

## 1. 从哪里开始 / Start here

在 PyCharm 中打开 **这个文件夹本身**。使用 Python 3.12，终端工作目录设为本文件夹。

Open this folder as a PyCharm project. Use Python 3.12 and this folder as the working directory.

Windows PowerShell:

```powershell
py -3.12 -m venv .venv
.\.venv\Scripts\Activate.ps1
python -m pip install -r requirements.txt
```

Linux / macOS:

```bash
python3.12 -m venv .venv
source .venv/bin/activate
python -m pip install -r requirements.txt
```

依赖已在 Windows、Python 3.12 上验证。检索使用 CPU，不需要 CUDA、服务器、C++ 编译器或 GPU 模型。

The verified setup is Python 3.12 on Windows. Retrieval runs on the CPU; no GPU or compilation toolchain is required.

## 2. 直接复现已完成的指标 / Reproduce the saved metrics

这两步不需要 API key，不调用模型，不产生 API 费用：

These commands use the saved answers and make no API requests:

```powershell
python scripts/06_evaluate.py --recorded
python scripts/07_audit_results.py --recorded
```

查看 `outputs/recorded_evaluation/06_evaluation/summary.json` 和 `07_logs/audit_report.json`。

| 任务 / Task | 指标 / Metric | 最终结果 / Result |
|---|---|---:|
| Numeric (600) | Direction accuracy / 方向准确率 | 65.33% |
| Numeric (600) | Relative error ≤ 10% / 相对误差达标率 | 58.00% |
| Numeric (600) | Joint success / 联合成功率 | 46.67% |
| Numeric (600) | MAE | 18,480.63 |
| Numeric (600) | MAPE | 50.2357% |
| Numeric (600) | RMSE | 56,470.74 |
| Event (600) | Accuracy / 准确率 | 50.50% |
| Event (600) | Precision / 精确率 | 55.70% |
| Event (600) | Recall / 召回率 | 51.51% |
| Event (600) | F1 | 53.52% |

保存的 1200 个答案均可解析。审计为 `PASS_WITH_WARNINGS`：117 个事件回答有诊断一致性警告，主要为 confidence 与 probability_true 不一致。警告保留供分析，不改写模型答案，也不删除题目。

All 1200 saved answers parse successfully. The audit reports 117 diagnostic warnings, mainly confidence/probability disagreements. They remain visible and do not change or exclude answers.

## 3. 从输入重新运行 / Run the complete pipeline

00–04、06–07 均不调用 API。**05 会请求 OpenAI，产生费用**。默认两个题型都运行，共 1200 道题。

Stages 00–04 and 06–07 are offline. **Stage 05 makes paid OpenAI requests** for both task types by default.

```powershell
python scripts/00_check_environment.py
python scripts/01_validate_inputs.py
python scripts/02_prepare_indexes.py
python scripts/03_retrieve_subgraphs.py
python scripts/04_build_prompts.py
```

00–04 从附带图数据建立元数据和子图，不读取评估标签，不会重新抽取或修改源图。03 按集合并行执行，默认 3 个 CPU 进程；内存不足时使用 `--workers 1`。

Stages 00–04 use the bundled graph snapshots and question inputs. They do not read evaluation labels or rebuild/modify source graphs. Stage 03 uses three CPU workers by default; use `--workers 1` on a smaller machine.

PowerShell 中设置 key（只存入当前进程的环境变量，不写入工程文件）：

Set the API key in the terminal without saving it in project files:

```powershell
$secure = Read-Host "OpenAI API key" -AsSecureString
$env:OPENAI_API_KEY = [System.Net.NetworkCredential]::new("", $secure).Password
python scripts/05_run_predictions.py --dry-run
python scripts/05_run_predictions.py --limit 1
python scripts/05_run_predictions.py
```

中断后重复最后一条即可续跑；已记录的题目不会重新请求。只有无效输出需要补跑时使用：

Repeat the last command after an interruption to resume. To retry invalid outputs only:

```powershell
python scripts/05_run_predictions.py --retry-invalid
python scripts/06_evaluate.py
python scripts/07_audit_results.py
```

可选：`--task event` 或 `--task numeric` 只请求一种题型。评估仍要求两种题型的 1200 个有效答案齐全。每个响应即时写入 checkpoint，并输出实际 usage tokens 和参考单价估算费用。费用估计不是 OpenAI 账单。

Optional `--task event` or `--task numeric` limits new requests to one task. Full evaluation requires all 1200 valid answers. Every response is checkpointed with usage and estimated cost; estimates are not billing records.

## 4. 项目结构 / Project structure

```text
M1QuadGraph_Final/
├── README.md                  # 阅读入口 / Start here
├── config.yaml                # 唯一运行配置 / Single run configuration
├── requirements.txt           # 安装依赖 / Runtime dependencies
├── requirements-lock.txt      # 已验证的依赖版本 / Verified dependency versions
├── pyproject.toml
├── scripts/                   # 每阶段一个入口 / One entry point per stage
│   ├── 00_check_environment.py
│   ├── 01_validate_inputs.py
│   ├── 02_prepare_indexes.py
│   ├── 03_retrieve_subgraphs.py
│   ├── 04_build_prompts.py
│   ├── 05_run_predictions.py
│   ├── 06_evaluate.py
│   └── 07_audit_results.py
├── src/m1_quadgraph/           # 最终算法实现 / Final implementation
├── config/                    # 指标、单位、检索和预测规则 / Method rules
├── data/
│   ├── graphs/                # Company/Quarter，40 份图 / 40 graph snapshots
│   ├── questions/             # model_input 与 evaluation 分开 / Inputs and labels separated
│   ├── collections.json
│   └── manifest.json          # 输入文件 SHA256 / Input hashes
├── results/                   # 已完成且可审查的结果 / Saved experiment results
│   ├── retrievals.jsonl       # 完整子图和候选证据 / Complete retrieved subgraphs
│   ├── predictions.jsonl      # 1200 个最终答案 / Final answers
│   ├── responses.jsonl        # 1200 个原始模型响应和 usage / Raw responses and usage
│   ├── prompts.jsonl          # 1200 份实际请求、证据和引用映射 / Requests and evidence
│   ├── reference_summary.json # 最终指标 / Reference metrics
│   └── per_question_results.csv
├── docs/                      # 方法与文件说明 / Method and file guide
├── tests/                     # 离线测试 / Offline tests
└── outputs/                   # 自动生成的新输出 / Generated outputs
```

保存结果中原始响应的运行标识是实验溯源元数据，不是可切换的代码分支。工程代码不会依据这些历史标识选择算法。

Run identifiers in saved records preserve the original experiment provenance. They are not selectable implementations and do not control the current algorithm.

## 5. 方法和测试 / Method and tests

请读 [方法说明](docs/METHOD.md)、[阶段和文件说明](docs/FILES.md) 和 [验证报告](docs/VERIFICATION.md)。

See the method, file guide and verification report above. Run offline unit tests with:

```powershell
python -m unittest discover -s tests -v
```
