# None baseline

This is the no-retrieval baseline. It sends the same 1,200 forecasting
questions to the same frozen answer model, but supplies no corpus passages,
retrieved documents, graph nodes, labels, prior values, or future evidence.

The information cutoff is read from each QuadGraph's `quarter_config.json`.
For older graphs where that file is absent, only the frozen `graph_as_of`
metadata value is read from the BM25 `corpus_audit.json`; no BM25 passage or
retrieval result is read or supplied to the model.

Run from this project directory:

```powershell
python scripts\01_build_prompts.py
python -m pytest -q
python scripts\02_run_openai_direct.py --limit 1
python scripts\02_run_openai_direct.py
python scripts\05_evaluate.py
python scripts\06_audit_results.py
```

The historical `03_evaluate.py` and `04_audit_results.py` entry points remain
available, but `05` and `06` are the canonical names used across baselines.

Outputs are written to `D:\G-M\outputs\Baselines\None`.

