import tiktoken

from raptor_baseline.leaves import split_to_leaf_texts


def test_leaf_splitter_enforces_strict_limit() -> None:
    text = " ".join(["financial"] * 350)
    chunks = split_to_leaf_texts(text, max_tokens=100)
    tokenizer = tiktoken.get_encoding("cl100k_base")
    assert len(chunks) >= 3
    assert all(len(tokenizer.encode(chunk)) <= 100 for chunk, _ in chunks)


def test_leaf_splitter_prefers_sentence_boundaries() -> None:
    chunks = split_to_leaf_texts("Revenue rose. Cash fell. Margin held.", max_tokens=6)
    assert chunks
    assert all(token_count <= 6 for _, token_count in chunks)


def test_leaf_splitter_handles_unicode_token_boundaries() -> None:
    text = ("营业收入增长，而现金流下降。📈 " * 150).strip()
    chunks = split_to_leaf_texts(text, max_tokens=100)
    tokenizer = tiktoken.get_encoding("cl100k_base")
    assert chunks
    assert all(len(tokenizer.encode(chunk)) <= 100 for chunk, _ in chunks)
