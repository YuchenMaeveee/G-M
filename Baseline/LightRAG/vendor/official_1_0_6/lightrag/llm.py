"""OpenAI-only provider adapter for the vendored official LightRAG core.

The original provider module is retained as ``llm_official_reference.py``.
This adapter avoids importing unused Torch, Transformers, Ollama, and Bedrock
dependencies while preserving the two callables expected by LightRAG 1.0.6.
"""

from lightrag_baseline.provider import gpt_4o_mini_complete, openai_embedding

__all__ = ["gpt_4o_mini_complete", "openai_embedding"]
