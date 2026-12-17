from __future__ import annotations

import argparse
import ast
import csv
import os
import sys
import time
from pathlib import Path

from _bootstrap import PROJECT_ROOT  # noqa: F401

from greasoner_baseline.common import load_config


def _node_texts(path: Path) -> list[tuple[str, str, str]]:
    csv.field_size_limit(sys.maxsize)
    rows: list[tuple[str, str, str]] = []
    with path.open(encoding="utf-8-sig", newline="") as handle:
        for row in csv.DictReader(handle):
            attributes = ast.literal_eval(row["attributes"])
            parts = [f"name: {row['name']}", f"type: {row['type']}"]
            parts.extend(
                f"{key}: {value}"
                for key, value in attributes.items()
                if value is not None
            )
            rows.append((row["name"], row["type"], "\n".join(parts).strip()))
    return rows


def main() -> None:
    parser = argparse.ArgumentParser(
        description="Test the largest graph node with vLLM's in-process embed API."
    )
    parser.add_argument("--config", default="config_server.yaml")
    parser.add_argument("--company", default="Alphabet")
    parser.add_argument("--quarter", default="FY2025_Q1")
    parser.add_argument("--gpu-memory-utilization", type=float, default=0.20)
    args = parser.parse_args()

    cfg = load_config(args.config)
    model_path = Path(cfg["official"]["local_text_embedding_path"]).resolve()
    nodes_path = (
        Path(cfg["project"]["output_root"])
        / "02_indexes"
        / args.company
        / args.quarter
        / "processed"
        / "stage1"
        / "nodes.csv"
    )
    if not model_path.exists():
        raise FileNotFoundError(f"Embedding model not found: {model_path}")
    if not nodes_path.exists():
        raise FileNotFoundError(f"Graph nodes not found: {nodes_path}")

    rows = _node_texts(nodes_path)
    name, node_type, text = max(rows, key=lambda item: len(item[2]))

    print(f"CUDA_VISIBLE_DEVICES: {os.environ.get('CUDA_VISIBLE_DEVICES', '')}")
    print(f"model: {model_path}")
    print(f"node: {name}")
    print(f"node type: {node_type}")
    print(f"input characters: {len(text):,}")
    print("loading in-process Qwen embedding model...", flush=True)

    from vllm import LLM, PoolingParams

    llm = LLM(
        model=str(model_path),
        task="embed",
        enforce_eager=True,
        hf_overrides={"is_matryoshka": True},
        gpu_memory_utilization=args.gpu_memory_utilization,
    )

    started = time.perf_counter()
    outputs = llm.embed(
        [text],
        pooling_params=PoolingParams(dimensions=1024),
        truncate_prompt_tokens=-1,
        use_tqdm=True,
    )
    elapsed = time.perf_counter() - started
    embedding = outputs[0].outputs.embedding

    print("status: OK")
    print(f"elapsed seconds: {elapsed:.3f}")
    print(f"vectors: {len(outputs)}")
    print(f"dimensions: {len(embedding)}")


if __name__ == "__main__":
    main()
