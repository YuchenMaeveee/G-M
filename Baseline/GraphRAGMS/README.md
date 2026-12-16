# GraphRAGMS baseline

Independent Microsoft GraphRAG baseline for the G-Reasoner comparison.

## Locations

- Code: `C:/Users/MYC/PycharmProjects/pythonProject3/GraphRAGMS`
- Outputs: `D:/G-M/outputs/Baselines/GraphRAGMS`

## Pipeline

1. `00_check_environment.py`
2. `01_prepare_inputs.py`
3. `02_initialize_workspaces.py`
4. `03_build_indexes.py`
5. `04_run_global_search.py`
6. `05_materialize_predictions.py`
7. `06_evaluate.py`
8. `07_audit_results.py`

Pinned experiment configuration:

- Microsoft GraphRAG: `3.3.0`
- Indexing and answer model: `gpt-4o-mini-2024-07-18`
- Embedding model: `text-embedding-3-small`
- Query mode: `global`
- Community level: `2`
- Dynamic community selection: disabled
- Forecast-adapted Global Search map/reduce prompts: `graphrag_ms_global_forecast_v3`

Global Search is the answer-producing Microsoft GraphRAG map-reduce query. The
pipeline does not run a second answer LLM after it. `04_run_global_search.py`
stores a resumable checkpoint, raw responses, context provenance, approximate
token usage, and estimated cost. It also refreshes partial prediction files.

After all 40 indexes are complete, validate prompt construction without an API
call:

```powershell
python scripts\04_run_global_search.py --limit 1 --dry-run
```

Then run one paid smoke-test query:

```powershell
python scripts\04_run_global_search.py --limit 1
```

The same command can be rerun safely. Completed `sample_id` values are skipped.
If the manifest reports JSON parse failures, rerun only those failed rows with:

```powershell
python scripts\04_run_global_search.py --retry-parse-failures
```

After checking one-query output and cost, run all remaining queries with:

```powershell
python scripts\04_run_global_search.py
python scripts\05_materialize_predictions.py
python scripts\06_evaluate.py
python scripts\07_audit_results.py
```

## Local Search variant

The `GraphRAGMSLocal` variant reuses the 40 standard indexes under
`GraphRAGMS/02_indexes`. Global and Local artifacts are stored together under
`D:/G-M/outputs/Baselines/GraphRAGMS` with method-specific filenames, so Local
does not copy indexes or overwrite Global results.

Validate all prerequisites without an API call:

```powershell
python scripts\04_run_local_search.py --limit 1 --dry-run
```

Run the first paid Q01 smoke test only after the dry-run reports `40/40` ready:

```powershell
python scripts\04_run_local_search.py --limit 1
```

Local Search uses the frozen `gpt-4o-mini-2024-07-18` answer model and
`text-embedding-3-small` query embedding model. Its checkpoint is
`03_retrieval/local_search_checkpoint.jsonl`; Local predictions and evaluation
files use the `local_` prefix alongside the Global files.

After the first workspace is complete, build the remaining 39 indexes with:

```powershell
python scripts\03_build_indexes.py --start-index 2
```

The command checks required outputs and completed workflows, skips complete
workspaces, writes `03_index_build_status.json`, and stops at the first failure
so the same command can be rerun safely.

If the first workspace is incomplete only because community reports or vector
embeddings are missing, repair those stages without rerunning graph extraction:

```powershell
python scripts\03_repair_first_index.py
```

