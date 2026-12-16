from __future__ import annotations

import os
import subprocess
import sys
from pathlib import Path
from typing import Any

import yaml
from graphrag.config.load_config import load_config as load_graphrag_config

from .common import selected_pairs, sha256_file, write_json


def _slash(path: Path) -> str:
    return path.resolve().as_posix()


def _completion_model(
    model_id: str,
    *,
    temperature: int | float | None = None,
    reasoning_effort: str | None = None,
) -> dict[str, Any]:
    model = {
        "model_provider": "openai",
        "model": model_id,
        "auth_method": "api_key",
        "api_key": "${GRAPHRAG_API_KEY}",
        "retry": {"type": "exponential_backoff", "max_retries": 7},
    }
    if temperature is not None:
        model["call_args"] = {"temperature": temperature}
    if reasoning_effort is not None:
        model.setdefault("call_args", {})["reasoning_effort"] = reasoning_effort
    return model


def _embedding_model(model_id: str) -> dict[str, Any]:
    return {
        "model_provider": "openai",
        "model": model_id,
        "auth_method": "api_key",
        "api_key": "${GRAPHRAG_API_KEY}",
        "retry": {"type": "exponential_backoff", "max_retries": 7},
    }


def _initialize_official_files(
    workspace: Path,
    indexing_model: str,
    embedding_model: str,
    *,
    force: bool,
) -> None:
    executable = Path(sys.executable).parent / "graphrag.exe"
    command = [
        str(executable),
        "init",
        "--root",
        str(workspace),
        "--model",
        indexing_model,
        "--embedding",
        embedding_model,
    ]
    if force:
        command.append("--force")
    subprocess.run(command, check=True)

    generated_env = workspace / ".env"
    example_env = workspace / ".env.example"
    if generated_env.exists():
        if example_env.exists():
            example_env.unlink()
        generated_env.replace(example_env)


def _configure_workspace(
    cfg: dict[str, Any],
    workspace: Path,
    input_dir: Path,
) -> None:
    settings_path = workspace / "settings.yaml"
    settings = yaml.safe_load(settings_path.read_text(encoding="utf-8"))

    indexing_model_id = str(cfg["indexing_model"]["model_id"])
    query_model_id = str(cfg["answer_model"]["model_id"])
    embedding_model_id = str(cfg["embedding"]["model_id"])

    settings["completion_models"] = {
        "indexing_completion_model": _completion_model(
            indexing_model_id,
            temperature=cfg["indexing_model"].get("temperature"),
        ),
        "query_completion_model": _completion_model(
            query_model_id,
            temperature=cfg["answer_model"].get("temperature"),
        ),
    }
    settings["embedding_models"] = {
        "default_embedding_model": _embedding_model(embedding_model_id)
    }
    settings["input"] = {
        "type": "jsonl",
        "file_pattern": ".*\\.jsonl",
        "id_column": "id",
        "title_column": "title",
        "text_column": "text",
    }
    settings["chunking"] = {
        "type": "tokens",
        "size": int(cfg["graphrag"]["chunk_size"]),
        "overlap": int(cfg["graphrag"]["chunk_overlap"]),
        "encoding_model": str(cfg["graphrag"]["encoding_model"]),
    }
    settings["input_storage"] = {"type": "file", "base_dir": _slash(input_dir)}
    settings["output_storage"] = {
        "type": "file",
        "base_dir": _slash(workspace / "output"),
    }
    settings["reporting"] = {
        "type": "file",
        "base_dir": _slash(workspace / "logs"),
    }
    settings["cache"] = {
        "type": "json",
        "storage": {"type": "file", "base_dir": _slash(workspace / "cache")},
    }
    settings["vector_store"] = {
        "type": "lancedb",
        "db_uri": _slash(workspace / "output" / "lancedb"),
        "index_schema": {
            "entity_description": {
                "index_name": "entity_description",
                "vector_size": int(cfg["embedding"]["vector_size"])
            },
            "text_unit_text": {
                "index_name": "text_unit_text",
                "vector_size": int(cfg["embedding"]["vector_size"])
            },
            "community_full_content": {
                "index_name": "community_full_content",
                "vector_size": int(cfg["embedding"]["vector_size"])
            },
        },
    }

    settings["embed_text"]["embedding_model_id"] = "default_embedding_model"
    settings["embed_text"]["names"] = [
        "entity_description",
        "community_full_content",
        "text_unit_text",
    ]
    settings["extract_graph"]["completion_model_id"] = "indexing_completion_model"
    settings["summarize_descriptions"]["completion_model_id"] = (
        "indexing_completion_model"
    )
    settings["extract_claims"]["enabled"] = False
    settings["extract_claims"]["completion_model_id"] = "indexing_completion_model"
    settings["community_reports"]["completion_model_id"] = (
        "indexing_completion_model"
    )
    settings["local_search"]["completion_model_id"] = "query_completion_model"
    settings["local_search"]["embedding_model_id"] = "default_embedding_model"
    settings["global_search"]["completion_model_id"] = "query_completion_model"
    settings["drift_search"]["completion_model_id"] = "query_completion_model"
    settings["drift_search"]["embedding_model_id"] = "default_embedding_model"
    settings["basic_search"]["completion_model_id"] = "query_completion_model"
    settings["basic_search"]["embedding_model_id"] = "default_embedding_model"
    settings["snapshots"]["graphml"] = True
    settings["snapshots"]["embeddings"] = False

    settings_path.write_text(
        yaml.safe_dump(settings, sort_keys=False, allow_unicode=True),
        encoding="utf-8",
    )


def _validate_workspace(workspace: Path) -> None:
    previous = os.environ.get("GRAPHRAG_API_KEY")
    if not previous:
        os.environ["GRAPHRAG_API_KEY"] = "CONFIG_VALIDATION_ONLY"
    try:
        load_graphrag_config(workspace)
    finally:
        if previous is None:
            os.environ.pop("GRAPHRAG_API_KEY", None)
        else:
            os.environ["GRAPHRAG_API_KEY"] = previous


def initialize_workspaces(
    cfg: dict[str, Any],
    *,
    company: str | None = None,
    quarter: str | None = None,
    limit: int | None = None,
    force: bool = False,
    refresh_config_only: bool = False,
) -> dict[str, Any]:
    if limit is not None and limit < 1:
        raise ValueError("--limit must be at least 1")
    if force and refresh_config_only:
        raise ValueError("--force and --refresh-config-only cannot be combined")

    output_root = Path(cfg["project"]["output_root"])
    input_root = output_root / "01_input"
    workspace_root = output_root / "02_indexes"
    pairs = selected_pairs(cfg, company=company, quarter=quarter)
    if limit is not None:
        pairs = pairs[:limit]

    initialized = 0
    refreshed = 0
    skipped = 0
    manifests: list[dict[str, Any]] = []
    for pair_index, (pair_company, pair_quarter) in enumerate(pairs, start=1):
        input_dir = input_root / pair_company / pair_quarter / "input"
        documents_path = input_dir / "documents.jsonl"
        if not documents_path.exists():
            raise FileNotFoundError(f"Missing prepared input: {documents_path}")

        workspace = workspace_root / pair_company / pair_quarter
        settings_path = workspace / "settings.yaml"
        existed = settings_path.exists()
        if refresh_config_only:
            if not existed:
                raise FileNotFoundError(f"Missing workspace settings: {settings_path}")
            _configure_workspace(cfg, workspace, input_dir)
            refreshed += 1
            action = "REFRESHED"
        elif not existed or force:
            workspace.mkdir(parents=True, exist_ok=True)
            _initialize_official_files(
                workspace,
                str(cfg["indexing_model"]["model_id"]),
                str(cfg["embedding"]["model_id"]),
                force=force,
            )
            _configure_workspace(cfg, workspace, input_dir)
            initialized += 1
            action = "INITIALIZED"
        else:
            skipped += 1
            action = "SKIPPED"

        _validate_workspace(workspace)
        prompts = sorted((workspace / "prompts").glob("*.txt"))
        manifest = {
            "company": pair_company,
            "quarter": pair_quarter,
            "workspace": str(workspace),
            "settings_path": str(settings_path),
            "settings_sha256": sha256_file(settings_path),
            "input_path": str(documents_path),
            "input_sha256": sha256_file(documents_path),
            "prompt_files": len(prompts),
            "indexing_model": cfg["indexing_model"]["model_id"],
            "query_model": cfg["answer_model"]["model_id"],
            "embedding_model": cfg["embedding"]["model_id"],
            "query_mode": cfg["graphrag"]["query_mode"],
            "chunk_size": cfg["graphrag"]["chunk_size"],
            "api_calls": 0,
        }
        write_json(workspace / "workspace_manifest.json", manifest)
        manifests.append(manifest)
        print(
            f"[{pair_index}/{len(pairs)}] {pair_company} {pair_quarter}: {action} "
            f"({len(prompts)} prompts)"
        )

    expected = int(cfg["experiment"]["expected_company_quarters"])
    result = {
        "status": "WORKSPACES_INITIALIZED"
        if len(manifests) == expected
        else "PARTIAL",
        "method": "GraphRAGMS",
        "graphrag_version": cfg["graphrag"]["package_version"],
        "company_quarters": len(manifests),
        "initialized": initialized,
        "refreshed": refreshed,
        "skipped": skipped,
        "expected_company_quarters": expected,
        "indexing_model": cfg["indexing_model"]["model_id"],
        "query_model": cfg["answer_model"]["model_id"],
        "embedding_model": cfg["embedding"]["model_id"],
        "query_mode": cfg["graphrag"]["query_mode"],
        "api_calls": 0,
    }
    if company is None and quarter is None and limit is None:
        if len(manifests) != expected:
            raise ValueError(f"Expected {expected} workspaces, found {len(manifests)}")
        write_json(workspace_root / "manifest.json", result)
    return result
