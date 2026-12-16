from none_baseline.prompts import SYSTEM_PROMPT, user_prompt


def test_none_prompt_contains_no_retrieved_evidence() -> None:
    row = {
        "company": "Alphabet",
        "source_quarter": "FY2025_Q1",
        "information_cutoff": "2025-04-25T23:59:59Z",
        "target_start": "2025-04-01",
        "target_end": "2025-06-30",
        "target_as_of_date": None,
        "question": "What will cash be?",
        "unit": "USD million",
        "answer_format": "number",
        "resolution_rule": None,
    }
    marker = "[NO RETRIEVED EVIDENCE — NONE BASELINE]"
    prompt = user_prompt(row, marker)
    assert marker in prompt
    assert '"evidence_ids": []' in prompt
    assert "no-retrieval baseline" in SYSTEM_PROMPT


def test_boolean_prompt_uses_boolean_schema() -> None:
    row = {
        "company": "Alphabet",
        "source_quarter": "FY2025_Q1",
        "information_cutoff": "2025-04-25T23:59:59Z",
        "target_start": None,
        "target_end": None,
        "target_as_of_date": "2025-06-30",
        "question": "Will an event occur?",
        "unit": None,
        "answer_format": "TRUE/FALSE",
        "resolution_rule": "Public disclosure",
    }
    prompt = user_prompt(row, "[NO RETRIEVED EVIDENCE — NONE BASELINE]")
    assert '"answer": true_or_false' in prompt
    assert '"probability_true": number' in prompt

