# RAPTOR baseline

This project adapts the official RAPTOR implementation to the 40 frozen
company-quarter corpora in the G-M experiment.

## Frozen method contract

- Official source: `parthsarthi03/raptor`, commit
  `7da1d48a7e1d7dec61a63c9d9aae84e2dfaa5767`.
- Leaves: sentence-preserving chunks of at most 100 `cl100k_base` tokens.
- Embeddings: `sentence-transformers/multi-qa-mpnet-base-cos-v1`, pinned revision.
- Tree: UMAP plus soft GMM clustering, recursively summarized for at most five layers.
- Retrieval: collapsed tree with a 2,000-token context budget.
- Final reasoning: `gpt-4o-mini-2024-07-18`, matching the other baselines.

The original RAPTOR paper used `gpt-3.5-turbo` for tree summaries. OpenAI shut
that model down on 2026-10-23, so this experiment substitutes the already-frozen
`gpt-4o-mini-2024-07-18` and records the deviation in every tree manifest.

No labels, future evidence, or post-cutoff documents are used during input
preparation, tree construction, retrieval, or prompt construction.

## Stages

1. `01_prepare_inputs.py`: audit and freeze 40 pre-cutoff corpora (no API).
2. `02_download_embedding_model.py`: download and verify the pinned SBERT
   model under `D:/G-M/models/retrievers` (no OpenAI API or corpus upload).
3. `03_prepare_leaves_and_embeddings.py`: split 100-token leaves and embed all
   40 corpora locally (no OpenAI API or corpus upload).
4. `04_build_raptor_trees.py`: recursively cluster nodes and build 40 RAPTOR
   trees with checkpointed OpenAI summaries. Use `--max-new-summaries 1` for
   the paid API smoke test; reruns reuse every completed summary.
5. `05_retrieve_collapsed_tree.py`: rank nodes from every tree layer with the
   same SBERT model and retrieve collapsed-tree context for 1,200 questions
   under the frozen 2,000-token budget (no OpenAI API).
6. `06_build_prompts.py`: build 1,200 answer prompts from the frozen RAPTOR
   retrieval results (no API). The system instruction and answer schemas match
   BM25/ColBERTv2; only the evidence blocks contain RAPTOR leaves and summaries.
7. `07_run_openai_direct.py`: run the same frozen answer model through the
   OpenAI Responses API with strict JSON Schema output and resumable local
   checkpoints. Always use `--limit 1` for the first paid smoke test.
8. `08_evaluate.py`: evaluate with the same frozen contract as the other
   baselines. A numeric forecast succeeds only when its direction relative to
   the prior quarter is correct and its relative error is at most 10%.
9. `09_audit_results.py`: audit all RAPTOR artifacts, leakage constraints,
   retrieval budgets, prompt/prediction alignment, and evaluation completeness.

