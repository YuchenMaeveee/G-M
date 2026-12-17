from __future__ import annotations

import argparse
import ast
import csv
import sys
import time
from pathlib import Path

from _bootstrap import PROJECT_ROOT  # noqa: F401

from greasoner_baseline.common import load_config
from greasoner_baseline.embedding import SentenceTransformerQwen3TextEmbModel


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--config", default="config_server.yaml")
    parser.add_argument("--company", default="Alphabet")
    parser.add_argument("--quarter", default="FY2025_Q1")
    args = parser.parse_args()

    cfg = load_config(args.config)
    csv.field_size_limit(sys.maxsize)
    nodes_path = (
        Path(cfg["project"]["output_root"])
        / "02_indexes"
        / args.company
        / args.quarter
        / "processed"
        / "stage1"
        / "nodes.csv"
    )
    rows: list[tuple[str, str]] = []
    with nodes_path.open(encoding="utf-8-sig", newline="") as handle:
        for row in csv.DictReader(handle):
            attributes = ast.literal_eval(row["attributes"])
            parts = [f"name: {row['name']}", f"type: {row['type']}"]
            parts.extend(
                f"{key}: {value}"
                for key, value in attributes.items()
                if value is not None
            )
            rows.append((row["name"], "\n".join(parts).strip()))

    name, text = max(rows, key=lambda item: len(item[1]))
    retrieval = cfg["retrieval"]
    print(f"node: {name}")
    print(f"input characters: {len(text):,}")
    print("loading pinned Qwen3 SentenceTransformers backend...", flush=True)
    model = SentenceTransformerQwen3TextEmbModel(
        text_emb_model_name=cfg["official"]["local_text_embedding_path"],
        normalize=True,
        batch_size=1,
        passage_instruct=None,
        truncate_dim=1024,
        max_seq_length=int(retrieval["embedding_max_seq_length"]),
        device=str(retrieval["embedding_device"]),
    )
    started = time.perf_counter()
    embeddings = model.encode([text], is_query=False, show_progress_bar=True)
    elapsed = time.perf_counter() - started
    print("status: OK")
    print(f"elapsed seconds: {elapsed:.3f}")
    print(f"shape: {tuple(embeddings.shape)}")
    print(f"device returned: {embeddings.device}")
    print(f"l2 norm: {embeddings[0].norm().item():.8f}")


if __name__ == "__main__":
    main()
