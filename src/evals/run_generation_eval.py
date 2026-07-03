"""End-to-end generation evaluation over the golden dataset.

Runs the full ReAct agent on every golden query, then scores each answer:

  - faithfulness      — LLM judge: fraction of factual claims supported by the
                        cited chunks (RAGAS-style)
  - answer_relevance  — LLM judge: does the answer actually address the query? (0-1)
  - context_precision — LLM judge: fraction of retrieved chunks relevant to the query
  - keyword_hit_rate  — deterministic: fraction of expected_answer_contains terms
                        present in the answer (no LLM, catches regressions cheaply)

Requires a populated index (scripts/download_samples.py + scripts/ingest.py)
and Bedrock access. Results are written as JSON for src.evals.report.
"""
import argparse
import json
import re
from pathlib import Path
from typing import Any

from src.agents.graph import build_agent
from src.agents.llm import BedrockLLM
from src.storage.db import SessionLocal

JUDGE_SYSTEM = (
    "You are a strict evaluation judge for a retrieval-augmented QA system. "
    "Respond with ONLY a JSON object, no prose, no markdown fences."
)

FAITHFULNESS_PROMPT = """Given an answer and the source chunks it cites, decide for each factual claim in the answer whether it is supported by at least one chunk.

ANSWER:
{answer}

SOURCE CHUNKS:
{chunks}

Return JSON: {{"claims_total": <int>, "claims_supported": <int>}}"""

RELEVANCE_PROMPT = """Rate how well this answer addresses the question, from 0.0 (off-topic or non-answer) to 1.0 (fully addresses it). Judge relevance only, not correctness.

QUESTION: {query}

ANSWER: {answer}

Return JSON: {{"relevance": <float>}}"""

PRECISION_PROMPT = """For each retrieved chunk, decide whether it is relevant to answering the question.

QUESTION: {query}

CHUNKS:
{chunks}

Return JSON: {{"chunks_total": <int>, "chunks_relevant": <int>}}"""


def parse_judge_json(text: str) -> dict[str, Any]:
    """Extract the first JSON object from judge output. Empty dict on failure."""
    match = re.search(r"\{.*\}", text, re.DOTALL)
    if not match:
        return {}
    try:
        parsed = json.loads(match.group(0))
        return parsed if isinstance(parsed, dict) else {}
    except json.JSONDecodeError:
        return {}


def keyword_hit_rate(answer: str, expected_terms: list[str]) -> float:
    """Fraction of expected terms present in the answer (case-insensitive)."""
    if not expected_terms:
        return 1.0
    lowered = answer.lower()
    return sum(term.lower() in lowered for term in expected_terms) / len(expected_terms)


def format_chunks(citations: list[dict[str, Any]]) -> str:
    return "\n\n".join(f"[{c['id']}] {c['content']}" for c in citations) or "(none)"


def judge_row(
    llm: BedrockLLM, query: str, answer: str, citations: list[dict[str, Any]]
) -> dict[str, float]:
    """Score one answer with the three LLM-judged metrics."""
    chunks_text = format_chunks(citations)
    scores: dict[str, float] = {}

    text, _, _ = llm.invoke(
        JUDGE_SYSTEM, FAITHFULNESS_PROMPT.format(answer=answer, chunks=chunks_text)
    )
    parsed = parse_judge_json(text)
    total = parsed.get("claims_total") or 0
    scores["faithfulness"] = (parsed.get("claims_supported", 0) / total) if total else 0.0

    text, _, _ = llm.invoke(JUDGE_SYSTEM, RELEVANCE_PROMPT.format(query=query, answer=answer))
    scores["answer_relevance"] = float(parse_judge_json(text).get("relevance", 0.0))

    text, _, _ = llm.invoke(JUDGE_SYSTEM, PRECISION_PROMPT.format(query=query, chunks=chunks_text))
    parsed = parse_judge_json(text)
    total = parsed.get("chunks_total") or 0
    scores["context_precision"] = (parsed.get("chunks_relevant", 0) / total) if total else 0.0

    return scores


def evaluate(dataset: Path, tenant_id: str, limit: int | None = None) -> dict[str, Any]:
    """Run the agent + judges over the golden dataset. Returns averaged metrics."""
    db = SessionLocal()
    agent = build_agent(db)
    llm = BedrockLLM()

    rows = [json.loads(line) for line in dataset.open()]
    if limit:
        rows = rows[:limit]

    totals: dict[str, list[float]] = {
        "faithfulness": [], "answer_relevance": [], "context_precision": [], "keyword_hit_rate": []
    }
    errors = 0
    for i, row in enumerate(rows, start=1):
        # One bad row must not sink the whole (paid) run — score it zero and move on
        try:
            state = agent.invoke(
                {"query": row["query"], "tenant_id": tenant_id, "user_id": "eval", "iteration": 0}
            )
            answer = state.get("answer", "")
            # Judge against FULL chunk text (state["citations"] is truncated to
            # 200 chars for API payloads — judging against stubs tanks faithfulness)
            judge_chunks = [
                {"id": str(i + 1), "content": c["content"]}
                for i, c in enumerate(state.get("all_retrieved_chunks", []))
            ]
            scores = judge_row(llm, row["query"], answer, judge_chunks)
            scores["keyword_hit_rate"] = keyword_hit_rate(
                answer, row.get("expected_answer_contains", [])
            )
        except Exception as exc:
            errors += 1
            scores = dict.fromkeys(totals, 0.0)
            print(f"  [{i}/{len(rows)}] ERROR: {type(exc).__name__}: {str(exc)[:120]}")
        for metric, value in scores.items():
            totals[metric].append(value)
        print(f"  [{i}/{len(rows)}] " + "  ".join(f"{m}={v:.2f}" for m, v in scores.items()))

    db.close()
    n = len(rows)
    return (
        {"n": n, "errors": errors}
        | {m: (sum(v) / n if n else 0.0) for m, v in totals.items()}
    )


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--dataset", type=Path, required=True)
    parser.add_argument("--tenant", default="default")
    parser.add_argument("--limit", type=int, default=None, help="Evaluate only the first N rows")
    parser.add_argument("--output", type=Path, default=Path("data/evals/results/generation.json"))
    args = parser.parse_args()

    results = evaluate(args.dataset, args.tenant, args.limit)

    print(f"\nRows:              {results['n']}")
    print(f"Faithfulness:      {results['faithfulness']:.3f}")
    print(f"Answer relevance:  {results['answer_relevance']:.3f}")
    print(f"Context precision: {results['context_precision']:.3f}")
    print(f"Keyword hit rate:  {results['keyword_hit_rate']:.3f}")

    args.output.parent.mkdir(parents=True, exist_ok=True)
    args.output.write_text(json.dumps(results, indent=2))
    print(f"\nWrote {args.output}")


if __name__ == "__main__":
    main()
