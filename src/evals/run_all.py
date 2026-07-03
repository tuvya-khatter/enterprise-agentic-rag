"""Run the full evaluation suite: retrieval metrics, generation metrics, ablations.

    python -m src.evals.run_all                       # retrieval + generation
    python -m src.evals.run_all --ablate              # + baseline comparison table
    python -m src.evals.run_all --skip-generation     # retrieval only (no agent calls)

--ablate re-runs the retrieval eval in four configurations so every number in
the README's baseline-vs-hybrid table is reproducible from one command:

    vector          pgvector cosine only
    bm25            keyword search only
    hybrid          dense + sparse + RRF
    hybrid+rerank   RRF output re-ranked by the cross-encoder / Cohere reranker
"""
import argparse
import json
from pathlib import Path

from src.evals import run_generation_eval
from src.evals.run_retrieval_eval import evaluate as evaluate_retrieval
from src.retrieval.embeddings import BedrockEmbeddings
from src.retrieval.hybrid import HybridRetriever, RetrievedChunk
from src.retrieval.rerank import Reranker
from src.storage.db import SessionLocal

ABLATION_MODES = ["vector", "bm25", "hybrid", "hybrid+rerank"]


class ModedRetriever:
    """Adapter exposing .retrieve() for a fixed ablation mode (+ optional rerank)."""

    def __init__(self, retriever: HybridRetriever, mode: str, reranker: Reranker | None = None):
        self.retriever = retriever
        self.mode = mode.removesuffix("+rerank")
        self.reranker = reranker if mode.endswith("+rerank") else None

    def retrieve(self, query: str, tenant_id: str, top_k: int) -> list[RetrievedChunk]:
        # Over-fetch when reranking so the reranker has candidates to demote
        fetch_k = top_k * 3 if self.reranker else top_k
        chunks = self.retriever.retrieve(query, tenant_id, top_k=fetch_k, mode=self.mode)
        if self.reranker:
            chunks = self.reranker.rerank(query, chunks, top_k=top_k)
        return chunks


def run_ablation(dataset: Path, tenant: str, k: int) -> dict[str, dict[str, float]]:
    """Evaluate retrieval under every ablation mode. Returns {mode: metrics}."""
    db = SessionLocal()
    retriever = HybridRetriever(db, BedrockEmbeddings())
    reranker = Reranker()

    results = {}
    for mode in ABLATION_MODES:
        moded = ModedRetriever(retriever, mode, reranker)
        results[mode] = evaluate_retrieval(dataset, moded, db, tenant, k)
        print(f"  {mode:<14} recall@{k}={results[mode]['recall_at_k']:.3f}  "
              f"mrr={results[mode]['mrr']:.3f}  ndcg@{k}={results[mode]['ndcg_at_k']:.3f}")

    db.close()
    return results


def print_ablation_table(results: dict[str, dict[str, float]], k: int) -> None:
    print(f"\n| Configuration | Recall@{k} | MRR | NDCG@{k} |")
    print("|---|---|---|---|")
    for mode, m in results.items():
        print(f"| {mode} | {m['recall_at_k']:.3f} | {m['mrr']:.3f} | {m['ndcg_at_k']:.3f} |")


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--dataset", type=Path, default=Path("data/evals/golden.jsonl"))
    parser.add_argument("--tenant", default="default")
    parser.add_argument("--k", type=int, default=10)
    parser.add_argument("--ablate", action="store_true", help="Compare retrieval configurations")
    parser.add_argument("--skip-generation", action="store_true", help="Skip agent/LLM-judge evals")
    parser.add_argument("--limit", type=int, default=None, help="Generation eval: first N rows only")
    parser.add_argument("--output-dir", type=Path, default=Path("data/evals/results"))
    args = parser.parse_args()

    args.output_dir.mkdir(parents=True, exist_ok=True)

    # ── Retrieval ──────────────────────────────────────────────────────────────
    if args.ablate:
        print("Retrieval ablation:")
        ablation = run_ablation(args.dataset, args.tenant, args.k)
        print_ablation_table(ablation, args.k)
        (args.output_dir / "retrieval_ablation.json").write_text(json.dumps(ablation, indent=2))
    else:
        print("Retrieval eval (hybrid):")
        db = SessionLocal()
        retriever = HybridRetriever(db, BedrockEmbeddings())
        scores = evaluate_retrieval(args.dataset, retriever, db, args.tenant, args.k)
        db.close()
        print(f"  recall@{args.k}={scores['recall_at_k']:.3f}  "
              f"mrr={scores['mrr']:.3f}  ndcg@{args.k}={scores['ndcg_at_k']:.3f}")
        (args.output_dir / "retrieval.json").write_text(json.dumps(scores, indent=2))

    # ── Generation ─────────────────────────────────────────────────────────────
    if not args.skip_generation:
        print("\nGeneration eval (agent + LLM judges):")
        gen = run_generation_eval.evaluate(args.dataset, args.tenant, args.limit)
        print(f"  faithfulness={gen['faithfulness']:.3f}  relevance={gen['answer_relevance']:.3f}  "
              f"precision={gen['context_precision']:.3f}  keywords={gen['keyword_hit_rate']:.3f}")
        (args.output_dir / "generation.json").write_text(json.dumps(gen, indent=2))

    print(f"\nResults written to {args.output_dir}/ — render with: python -m src.evals.report")


if __name__ == "__main__":
    main()
