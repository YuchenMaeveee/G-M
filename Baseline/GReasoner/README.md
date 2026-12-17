# G-Reasoner financial-forecasting baseline

This project is a thin, auditable wrapper around the official G-Reasoner v2.0.0
implementation. It reuses the existing 40 accepted QuadGraphs and never runs a
new graph-construction pipeline.

## Fixed method contract

- Official code: `RManLuo/gfm-rag` tag `v2.0.0`, commit
  `ffc6ac61ed7ca85aa2380c110440f680ec8d73ce`.
- Checkpoint: `rmanluo/G-reasoner-34M`, revision
  `a3a4ed2c62281e1c3e0551bd42f2072d9204674f`.
- Checkpoint text encoder: `Qwen/Qwen3-Embedding-0.6B`.
- Existing QuadGraph nodes and edges are mechanically adapted to the official
  `nodes.csv`, `relations.csv`, and `edges.csv` contract.
- Test labels are excluded from indexing, retrieval, and prompts.
- Final answers use `gpt-4o-mini-2024-07-18`, temperature 0, strict JSON.

## Scripts

1. `00_check_environment.py` checks the wrapper and reports whether the official
   Linux/GPU runtime is installed. It makes no API calls.
2. `01_validate_inputs.py` audits all 40 QuadGraphs and 1,200 questions.
3. `02_prepare_indexes.py` creates pre-built stage1 files without rebuilding the
   graphs or calling an LLM.
4. `03_retrieve_greasoner.py` runs the official 34M checkpoint and records NER
   token usage. This is the first script that may call OpenAI.
5. `04_build_prompts.py` creates the frozen financial forecasting prompts.
6. `05_run_answer_llm.py` runs the final answer model with resumable checkpoints
   and exact API token accounting.
7. `06_evaluate.py` applies the shared numeric and boolean evaluation contract.
8. `07_audit_results.py` performs the final completeness and leakage audit.

## Runtime split

Windows/PyCharm can run scripts 00-02 and inspect every artifact. The official
v2.0.0 runtime includes CUDA FAISS and vLLM dependencies, so scripts 03 onward
should be executed in the Linux A100 environment. Do not install
`requirements-runtime-linux.txt` into the Windows environment.

## Safe first run

```powershell
python scripts\00_check_environment.py --config config.yaml
python scripts\01_validate_inputs.py --config config.yaml
python scripts\02_prepare_indexes.py --config config.yaml --limit 1
python scripts\03_retrieve_greasoner.py --config config.yaml --limit 1 --dry-run
```

No script automatically trains or fine-tunes G-Reasoner. The 1,200 evaluation
questions must never be used as training supervision.

