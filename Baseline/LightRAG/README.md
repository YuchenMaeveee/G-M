# LightRAG baseline

Paper-faithful LightRAG baseline for the G-Reasoner comparison.

## Fixed experiment contract

- Official core: HKUDS LightRAG `v1.0.6` (`b7a2d336...`)
- Query mode: `hybrid` (combined low-level and high-level retrieval)
- Chunk size: `1200`; overlap: `100`; gleaning: `1`
- Indexing, keyword, and answer LLM: `gpt-4o-mini-2024-07-18`
- Embeddings: `text-embedding-3-small` (1536 dimensions)
- Forty isolated company-quarter indexes; no cross-quarter index sharing
- Input: the same temporally frozen BM25 corpus used by the other baselines
- Evaluation: the same direction + 10% relative-error numeric rule and boolean metrics

The vendored graph/index/retrieval code is the official 1.0.6 wheel. Only the
provider module is adapted to pin the OpenAI snapshot, avoid unused heavyweight
providers, and log token usage. No API call is made by steps 00 or 01.

## Pipeline

1. `00_check_environment.py`
2. `01_prepare_inputs.py`
3. `02_build_indexes.py` (paid)
4. `03_audit_pre_prediction.py`
5. `04_retrieve_hybrid.py` (paid keyword extraction + query embeddings)
6. `05_run_openai_direct.py` (paid answer generation)
7. `06_evaluate.py`
8. `07_audit_results.py`

All outputs are written under `D:/G-M/outputs/Baselines/LightRAG`.
