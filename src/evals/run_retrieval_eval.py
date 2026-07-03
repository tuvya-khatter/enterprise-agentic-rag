"""Retrieval evaluation: Recall@k, MRR, NDCG on labeled question-answer pairs.

Golden rows may label relevance at either granularity:
  - relevant_chunk_ids — exact chunk UUIDs (per-index labels, not portable)
  - relevant_doc_ids   — document external_ids (stable across re-ingestion;
                         this is what the committed golden.jsonl uses)

With doc-level labels, metrics are computed over the ranked list of *documents*
(order-preserving dedup of the retrieved chunks' parent documents).
"""
import argparse
import json
import math
from pathlib import Path

from sqlalchemy import text
from sqlalchemy.orm import Session

from src.retrieval.embeddings import BedrockEmbeddings
from src.retrieval.hybrid import HybridRetriever, RetrievedChunk
from src.storage.db import SessionLocal


def recall_at_k(relevant_ids: set[str], retrieved_ids: list[str], k: int) -> float:
    top_k = set(retrieved_ids[:k])
    if not relevant_ids:
        return 0.0
    return len(relevant_ids & top_k) / len(relevant_ids)


def mrr(relevant_ids: set[str], retrieved_ids: list[str]) -> float:
    for i, cid in enumerate(retrieved_ids, start=1):
        if cid in relevant_ids:
            return 1.0 / i
    return 0.0


def ndcg_at_k(relevant_ids: set[str], retrieved_ids: list[str], k: int) -> float:
    dcg = 0.0
    for i, cid in enumerate(retrieved_ids[:k], start=1):
        if cid in relevant_ids:
            dcg += 1.0 / math.log2(i + 1)
    ideal_dcg = sum(1.0 / math.log2(i + 1) for i in range(1, min(k, len(relevant_ids)) + 1))
    return dcg / ideal_dcg if ideal_dcg > 0 else 0.0


def load_doc_external_ids(db: Session, tenant_id: str) -> dict[str, str]:
    """Map document UUID (as text) → external_id for the tenant's corpus."""
    rows = db.execute(
        text("SELECT id::text AS id, external_id FROM documents WHERE tenant_id = :t"),
        {"t": tenant_id},
    ).mappings().all()
    return {r["id"]: r["external_id"] for r in rows if r["external_id"]}


def ranked_ids_for_row(
    row: dict,
    retrieved: list[RetrievedChunk],
    doc_id_map: dict[str, str],
) -> tuple[set[str], list[str]]:
    """Return (relevant_ids, ranked_retrieved_ids) at the row's label granularity."""
    if row.get("relevant_chunk_ids"):
        return set(row["relevant_chunk_ids"]), [c.chunk_id for c in retrieved]

    # Doc-level labels: rank documents by their best-ranked chunk (ordered dedup)
    ranked_docs: list[str] = []
    for c in retrieved:
        ext = doc_id_map.get(c.document_id)
        if ext and ext not in ranked_docs:
            ranked_docs.append(ext)
    return set(row.get("relevant_doc_ids", [])), ranked_docs


def evaluate(
    dataset: Path,
    retriever: HybridRetriever,
    db: Session,
    tenant_id: str,
    k: int,
) -> dict[str, float]:
    """Run retrieval over every golden row and average the metrics."""
    doc_id_map = load_doc_external_ids(db, tenant_id)

    results: dict[str, list[float]] = {"recall_at_k": [], "mrr": [], "ndcg_at_k": []}
    with dataset.open() as f:
        for line in f:
            row = json.loads(line)
            retrieved = retriever.retrieve(row["query"], tenant_id, top_k=k)
            relevant, retrieved_ids = ranked_ids_for_row(row, retrieved, doc_id_map)
            results["recall_at_k"].append(recall_at_k(relevant, retrieved_ids, k))
            results["mrr"].append(mrr(relevant, retrieved_ids))
            results["ndcg_at_k"].append(ndcg_at_k(relevant, retrieved_ids, k))

    n = len(results["recall_at_k"])
    if n == 0:
        raise SystemExit(f"No rows found in {dataset}")
    return {metric: sum(vals) / n for metric, vals in results.items()} | {"n": n}


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--dataset", type=Path, required=True)
    parser.add_argument("--tenant", default="default")
    parser.add_argument("--k", type=int, default=10)
    args = parser.parse_args()

    db = SessionLocal()
    retriever = HybridRetriever(db, BedrockEmbeddings())

    scores = evaluate(args.dataset, retriever, db, args.tenant, args.k)

    print(f"Rows:       {scores['n']:.0f}")
    print(f"Recall@{args.k}: {scores['recall_at_k']:.3f}")
    print(f"MRR:        {scores['mrr']:.3f}")
    print(f"NDCG@{args.k}:  {scores['ndcg_at_k']:.3f}")

    db.close()


if __name__ == "__main__":
    main()
