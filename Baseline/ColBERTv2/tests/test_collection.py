from colbertv2_baseline.collection import clean_tsv_text, split_text_to_passages


class DummyTokenizer:
    def encode(self, text, add_special_tokens=False, truncation=False):
        del add_special_tokens, truncation
        return text.split()

    def decode(self, token_ids, skip_special_tokens=True, clean_up_tokenization_spaces=True):
        del skip_special_tokens, clean_up_tokenization_spaces
        return " ".join(token_ids)


def test_tsv_text_is_single_line() -> None:
    assert clean_tsv_text("Revenue\nrose\t5%") == "Revenue rose 5%"


def test_tsv_text_handles_none() -> None:
    assert clean_tsv_text(None) == ""


def test_passage_windows_cover_long_text_with_overlap() -> None:
    text = " ".join(f"t{i}" for i in range(10))
    rows = split_text_to_passages(DummyTokenizer(), text, max_content_tokens=4, overlap_tokens=1)
    assert [row["text"] for row in rows] == [
        "t0 t1 t2 t3",
        "t3 t4 t5 t6",
        "t6 t7 t8 t9",
    ]

