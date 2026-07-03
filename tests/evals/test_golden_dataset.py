"""The committed golden dataset must stay valid — eval numbers depend on it."""
import json
from pathlib import Path

import pytest

GOLDEN = Path(__file__).parent.parent.parent / "data" / "evals" / "golden.jsonl"

VALID_DOC_IDS = {
    "wellarchitected-framework",
    "wellarchitected-operational-excellence-pillar",
    "wellarchitected-security-pillar",
    "wellarchitected-reliability-pillar",
    "wellarchitected-performance-efficiency-pillar",
    "wellarchitected-cost-optimization-pillar",
    "wellarchitected-sustainability-pillar",
}


@pytest.fixture(scope="module")
def rows() -> list[dict]:
    return [json.loads(line) for line in GOLDEN.open()]


def test_dataset_has_fifty_rows(rows):
    assert len(rows) == 50


def test_every_row_has_required_fields(rows):
    for row in rows:
        assert row["query"].strip()
        assert row["relevant_doc_ids"], f"no labels: {row['query']}"
        assert row["expected_answer_contains"], f"no keywords: {row['query']}"


def test_labels_reference_real_sample_documents(rows):
    for row in rows:
        unknown = set(row["relevant_doc_ids"]) - VALID_DOC_IDS
        assert not unknown, f"unknown doc ids {unknown} in: {row['query']}"


def test_no_duplicate_queries(rows):
    queries = [r["query"] for r in rows]
    assert len(queries) == len(set(queries))


def test_every_pillar_is_covered(rows):
    covered = {doc_id for r in rows for doc_id in r["relevant_doc_ids"]}
    assert covered == VALID_DOC_IDS
