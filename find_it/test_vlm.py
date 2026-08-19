"""Tests for the VLM frame-description second pass ("anything missing?").

These are pure unit tests: a scripted VLMClient subclass stands in for the
live server, so nothing here requires a VLM endpoint.
"""

import json
from pathlib import Path

from ai_clients import Config, VLMClient

VALID_ITEM = {
    "itemName": "red apple",
    "itemFeatures": "round fruit, bright red skin, small stem",
}
SECOND_ITEM = {
    "itemName": "green leaf",
    "itemFeatures": "broad leaf, vivid green color, smooth",
}
THIRD_ITEM = {
    "itemName": "wooden table",
    "itemFeatures": "flat top surface, four legs, brown",
}


class _FakeVLM(VLMClient):
    """VLMClient subclass that returns scripted ask() responses (no network)."""

    def __init__(self, config: Config, responses: list[str]) -> None:
        super().__init__(config)
        self.responses = list(responses)
        self.calls: list[str] = []

    def ask(self, image_path: Path, question: str, system_prompt: str | None = None) -> str:
        self.calls.append(question)
        if not self.responses:
            raise RuntimeError("no more scripted responses")
        return self.responses.pop(0)


def _make_client(responses: list[str], second_pass_on: bool = True, max_retries: int = 3):
    cfg = Config()
    cfg.vlm_second_pass_enabled = second_pass_on
    cfg.vlm_second_pass_prompt = (
        "Already spotted: {already_spotted}\nAnything missing? Same JSON as before."
    )
    cfg.vlm_second_pass_max_retries = max_retries
    return _FakeVLM(cfg, responses)


def test_second_pass_disabled_returns_only_first_pass():
    client = _make_client([json.dumps([VALID_ITEM])], second_pass_on=False)
    out = client.describe_frame(Path("dummy.jpg"))
    assert out == "1. red apple: round fruit, bright red skin, small stem"
    assert len(client.calls) == 1


def test_second_pass_merges_and_keeps_duplicates():
    first = [VALID_ITEM]
    second = [VALID_ITEM, SECOND_ITEM]  # duplicate of VALID_ITEM is kept (no dedup)
    client = _make_client([json.dumps(first), json.dumps(second)])
    out = client.describe_frame(Path("dummy.jpg"))
    lines = out.splitlines()
    assert lines[0].startswith("1. red apple")
    assert lines[1].startswith("2. red apple")  # duplicate preserved
    assert lines[2].startswith("3. green leaf")
    assert len(client.calls) == 2


def test_second_pass_prompt_embeds_spotted_objects():
    client = _make_client([json.dumps([VALID_ITEM]), json.dumps([SECOND_ITEM])])
    client.describe_frame(Path("dummy.jpg"))
    assert len(client.calls) == 2
    assert "Already spotted: red apple" in client.calls[1]
    assert "green leaf" not in client.calls[1]  # only first-pass objects fed back


def test_second_pass_retries_then_succeeds():
    first = [VALID_ITEM]
    # second pass: 2 malformed attempts then a valid one (max_retries=3)
    client = _make_client(
        [json.dumps(first), "not json", "also not json", json.dumps([THIRD_ITEM])]
    )
    out = client.describe_frame(Path("dummy.jpg"))
    lines = out.splitlines()
    assert lines[1].startswith("2. wooden table")
    assert len(client.calls) == 4  # 1 first-pass + 3 second-pass attempts


def test_second_pass_failure_is_harmless():
    first = [VALID_ITEM]
    # second pass: all 3 attempts malformed -> RuntimeError -> keep first pass
    client = _make_client([json.dumps(first), "bad", "bad", "bad"])
    out = client.describe_frame(Path("dummy.jpg"))
    assert out == "1. red apple: round fruit, bright red skin, small stem"
    assert len(client.calls) == 4
