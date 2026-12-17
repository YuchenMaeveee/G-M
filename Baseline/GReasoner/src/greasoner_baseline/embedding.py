from __future__ import annotations

from typing import Any

import torch
import torch.nn.functional as F


class SentenceTransformerQwen3TextEmbModel:
    """Qwen3 embedding backend using the pinned SentenceTransformers runtime.

    This preserves the checkpoint's Qwen3 model, query instruction, 1024
    dimensions, normalization, and deterministic left truncation while
    avoiding vLLM 0.10.2's hanging long-prompt pooling HTTP path.
    """

    def __init__(
        self,
        text_emb_model_name: str,
        normalize: bool = False,
        batch_size: int = 1,
        query_instruct: str | None = None,
        passage_instruct: str | None = None,
        truncate_dim: int | None = None,
        max_seq_length: int = 32768,
        device: str = "auto",
        **_: Any,
    ) -> None:
        from sentence_transformers import SentenceTransformer

        if batch_size < 1:
            raise ValueError("batch_size must be a positive integer")
        if max_seq_length < 1:
            raise ValueError("max_seq_length must be a positive integer")
        if device == "auto":
            device = "cuda" if torch.cuda.is_available() else "cpu"

        model_kwargs: dict[str, Any] = {"attn_implementation": "sdpa"}
        if device.startswith("cuda"):
            model_kwargs["torch_dtype"] = torch.bfloat16

        self.model = SentenceTransformer(
            text_emb_model_name,
            device=device,
            model_kwargs=model_kwargs,
            local_files_only=True,
        )
        self.model.max_seq_length = max_seq_length
        # Match vLLM truncate_prompt_tokens=-1: retain the last model-length
        # tokens rather than the first ones.
        self.model.tokenizer.truncation_side = "left"
        self.text_emb_model_name = text_emb_model_name
        self.normalize = normalize
        self.batch_size = batch_size
        self.query_instruct = query_instruct
        self.passage_instruct = passage_instruct
        self.truncate_dim = truncate_dim
        self.max_seq_length = max_seq_length
        self.device = device

    @staticmethod
    def _add_instruct(instruct: str | None, text: str) -> str:
        return text if instruct is None else f"{instruct}{text}"

    def encode(
        self,
        text: list[str],
        is_query: bool = False,
        show_progress_bar: bool = True,
    ) -> torch.Tensor:
        instruct = self.query_instruct if is_query else self.passage_instruct
        prepared = [self._add_instruct(instruct, value) for value in text]
        embeddings = self.model.encode(
            prepared,
            batch_size=self.batch_size,
            show_progress_bar=show_progress_bar,
            convert_to_tensor=True,
            normalize_embeddings=False,
        ).float()
        if self.truncate_dim is not None and self.truncate_dim > 0:
            embeddings = embeddings[:, : self.truncate_dim]
        if self.normalize:
            embeddings = F.normalize(embeddings, p=2, dim=1)
        return embeddings.cpu()
