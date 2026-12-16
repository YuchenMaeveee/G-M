from raptor_baseline.generation import SYSTEM_PROMPT, build_prompts


def _row(answer_format: str = "number") -> dict:
    return {
        "sample_id": "Alphabet|FY2025_Q1|abc",
        "company": "Alphabet",
        "source_quarter": "FY2025_Q1",
        "question_id": "Q01",
        "information_cutoff": "2025-04-25T23:59:59Z",
        "question": "What will cash be next quarter?",
        "answer_format": answer_format,
        "unit": "USD million",
        "target_start": None,
        "target_end": None,
        "target_as_of_date": None,
        "resolution_rule": "",
        "retrieval_method": "RAPTOR_collapsed_tree",
        "retrieved_tokens": 244,
        "retrieved": [
            {
                "rank": 1,
                "node_id": "L000001",
                "node_type": "leaf",
                "layer": 0,
                "document_type": "SEC_10Q",
                "unit_id": "UNIT:ONE",
                "available_time": "2025-04-25T00:00:00Z",
                "title": "Quarterly report",
                "source_document_id": "DOC:ONE",
                "provenance_locator": "PDF page 1",
                "children": [],
                "content": "Cash was 100.",
            },
            {
                "rank": 2,
                "node_id": "S01_000001",
                "node_type": "summary",
                "layer": 1,
                "document_type": "raptor_summary",
                "unit_id": None,
                "available_time": None,
                "title": "RAPTOR layer 1 summary",
                "source_document_id": None,
                "provenance_locator": None,
                "children": ["L000001"],
                "content": "Cash remained stable.",
            },
        ],
    }


def test_prompt_contains_leaf_and_summary_references() -> None:
    prompt = build_prompts([_row()], "raptor_adapted_v1")[0]
    assert prompt["retrieval_method"] == "RAPTOR_collapsed_tree"
    assert prompt["retrieved_node_ids"] == ["L000001", "S01_000001"]
    assert prompt["messages"][0] == {"role": "system", "content": SYSTEM_PROMPT}
    user_text = prompt["messages"][1]["content"]
    assert "[E1 | SEC_10Q | UNIT:ONE]" in user_text
    assert "[E2 | raptor_summary | S01_000001]" in user_text
    assert "RAPTOR node: summary; layer: 1" in user_text
    assert '"answer": number' in user_text


def test_boolean_prompt_uses_boolean_schema() -> None:
    user_text = build_prompts([_row("TRUE/FALSE")], "raptor_adapted_v1")[0][
        "messages"
    ][1]["content"]
    assert '"answer": true_or_false' in user_text
    assert '"probability_true": number' in user_text
