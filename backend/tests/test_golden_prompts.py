"""Load golden prompts from repo eval folder and validate structure."""

import json
from pathlib import Path

EVAL = Path(__file__).resolve().parents[2] / "eval" / "golden_prompts.json"


def test_golden_prompts_file_exists():
    assert EVAL.exists(), f"Missing {EVAL}"


def test_golden_prompts_schema():
    data = json.loads(EVAL.read_text(encoding="utf-8"))
    assert isinstance(data, list)
    for item in data:
        assert "id" in item
        assert "prompt" in item
        assert "expect" in item
        exp = item["expect"]
        assert "min_days" in exp or "max_days" in exp or "themes" in exp
