"""Integrity checks for the held-out RAG questions. No model needed."""

from __future__ import annotations

from pathlib import Path

import pytest

from evals.eval_set import ABSTAIN, ANSWERABLE, EVAL_SET
from evals.heldout_set import HELDOUT_SET

DOCS = Path(__file__).resolve().parent.parent / "data" / "sample_docs"
ANSWERABLE_ITEMS = [i for i in HELDOUT_SET if i["category"] == ANSWERABLE]


def test_size_and_mix():
    cats = [i["category"] for i in HELDOUT_SET]
    assert len(HELDOUT_SET) == 26
    assert cats.count(ANSWERABLE) == 12
    assert sum(i["expected_behavior"] == ABSTAIN for i in HELDOUT_SET) == 14


def test_ids_unique_and_distinct_from_main_set():
    ids = [i["id"] for i in HELDOUT_SET]
    assert len(ids) == len(set(ids))
    assert not set(ids) & {i["id"] for i in EVAL_SET}


def test_no_question_repeats_the_main_set():
    main = {i["question"].lower() for i in EVAL_SET}
    assert not [i["id"] for i in HELDOUT_SET if i["question"].lower() in main]


@pytest.mark.parametrize("item", ANSWERABLE_ITEMS, ids=lambda i: i["id"])
def test_evidence_is_verbatim_in_its_source_doc(item):
    text = (DOCS / item["source_doc"]).read_text(encoding="utf-8")
    assert item["evidence"] in text, f"{item['id']}: evidence not found in {item['source_doc']}"
    assert item["ground_truth"]


@pytest.mark.parametrize(
    "item", [i for i in HELDOUT_SET if i["category"] != ANSWERABLE], ids=lambda i: i["id"]
)
def test_abstain_items_explain_why(item):
    assert item["expected_behavior"] == ABSTAIN
    assert item["why_unanswerable"] and item["source_doc"] is None
