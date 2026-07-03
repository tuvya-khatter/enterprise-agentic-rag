"""Eval harness internals: judge parsing, keyword scoring, doc-level ranking, ablation modes."""
from src.evals.run_generation_eval import keyword_hit_rate, parse_judge_json
from src.evals.run_retrieval_eval import ranked_ids_for_row
from src.retrieval.hybrid import RetrievedChunk


def chunk(chunk_id: str, document_id: str) -> RetrievedChunk:
    return RetrievedChunk(
        chunk_id=chunk_id, document_id=document_id, content="...", score=0.5, metadata={}
    )


# ── parse_judge_json ──────────────────────────────────────────────────────────

def test_parses_clean_json():
    assert parse_judge_json('{"relevance": 0.9}') == {"relevance": 0.9}


def test_parses_json_wrapped_in_prose():
    text = 'Sure! Here is the result:\n{"claims_total": 3, "claims_supported": 2}\nDone.'
    assert parse_judge_json(text) == {"claims_total": 3, "claims_supported": 2}


def test_unparseable_output_returns_empty():
    assert parse_judge_json("the answer looks good to me") == {}


# ── keyword_hit_rate ──────────────────────────────────────────────────────────

def test_keyword_hit_rate_case_insensitive():
    assert keyword_hit_rate("Uses KMS and IAM.", ["kms", "iam"]) == 1.0


def test_keyword_hit_rate_partial():
    assert keyword_hit_rate("Uses KMS only.", ["kms", "iam"]) == 0.5


def test_keyword_hit_rate_no_expectations_is_perfect():
    assert keyword_hit_rate("anything", []) == 1.0


# ── doc-level ranking (ranked_ids_for_row) ────────────────────────────────────

def test_chunk_labels_take_precedence():
    row = {"relevant_chunk_ids": ["c1"], "relevant_doc_ids": ["ignored"]}
    relevant, ranked = ranked_ids_for_row(row, [chunk("c1", "u1"), chunk("c2", "u2")], {})
    assert relevant == {"c1"}
    assert ranked == ["c1", "c2"]


def test_doc_labels_dedupe_preserving_best_rank():
    row = {"relevant_doc_ids": ["security-pillar"]}
    retrieved = [chunk("c1", "u1"), chunk("c2", "u1"), chunk("c3", "u2")]
    doc_map = {"u1": "security-pillar", "u2": "framework"}
    relevant, ranked = ranked_ids_for_row(row, retrieved, doc_map)
    assert relevant == {"security-pillar"}
    assert ranked == ["security-pillar", "framework"]  # u1 deduped at rank 1


def test_unmapped_documents_are_dropped():
    row = {"relevant_doc_ids": ["security-pillar"]}
    _, ranked = ranked_ids_for_row(row, [chunk("c1", "unknown-uuid")], {})
    assert ranked == []


# ── ablation adapter ──────────────────────────────────────────────────────────

def test_moded_retriever_passes_mode_through():
    from src.evals.run_all import ModedRetriever

    class SpyRetriever:
        def __init__(self):
            self.calls = []

        def retrieve(self, query, tenant_id, top_k, mode):
            self.calls.append((query, tenant_id, top_k, mode))
            return []

    spy = SpyRetriever()
    ModedRetriever(spy, "bm25").retrieve("q", "t", top_k=10)
    assert spy.calls == [("q", "t", 10, "bm25")]


def test_moded_retriever_reranks_and_overfetches():
    from src.evals.run_all import ModedRetriever

    class SpyRetriever:
        def retrieve(self, query, tenant_id, top_k, mode):
            assert mode == "hybrid"
            assert top_k == 15  # 5 * 3 over-fetch for the reranker
            return [chunk(f"c{i}", "u1") for i in range(top_k)]

    class SpyReranker:
        def rerank(self, query, chunks, top_k):
            return chunks[:top_k]

    result = ModedRetriever(SpyRetriever(), "hybrid+rerank", SpyReranker()).retrieve(
        "q", "t", top_k=5
    )
    assert len(result) == 5
