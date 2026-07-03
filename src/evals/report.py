"""Render eval results (data/evals/results/*.json) as a Markdown report.

    python -m src.evals.report                # print to stdout + write report.md
    python -m src.evals.report --results-dir data/evals/results
"""
import argparse
import json
from pathlib import Path


def render(results_dir: Path) -> str:
    lines = ["# Evaluation report", ""]

    retrieval = results_dir / "retrieval.json"
    if retrieval.exists():
        m = json.loads(retrieval.read_text())
        lines += [
            "## Retrieval (hybrid)",
            "",
            "| Metric | Value |",
            "|---|---|",
            f"| Rows | {m['n']:.0f} |",
            f"| Recall@k | {m['recall_at_k']:.3f} |",
            f"| MRR | {m['mrr']:.3f} |",
            f"| NDCG@k | {m['ndcg_at_k']:.3f} |",
            "",
        ]

    ablation = results_dir / "retrieval_ablation.json"
    if ablation.exists():
        modes = json.loads(ablation.read_text())
        lines += ["## Retrieval ablation", "", "| Configuration | Recall@k | MRR | NDCG@k |", "|---|---|---|---|"]
        lines += [
            f"| {mode} | {m['recall_at_k']:.3f} | {m['mrr']:.3f} | {m['ndcg_at_k']:.3f} |"
            for mode, m in modes.items()
        ]
        lines.append("")

    generation = results_dir / "generation.json"
    if generation.exists():
        m = json.loads(generation.read_text())
        lines += [
            "## Generation (agent + LLM judges)",
            "",
            "| Metric | Value |",
            "|---|---|",
            f"| Rows | {m['n']:.0f} |",
            f"| Faithfulness | {m['faithfulness']:.3f} |",
            f"| Answer relevance | {m['answer_relevance']:.3f} |",
            f"| Context precision | {m['context_precision']:.3f} |",
            f"| Keyword hit rate | {m['keyword_hit_rate']:.3f} |",
            "",
        ]

    if len(lines) == 2:
        lines.append("_No results found. Run `python -m src.evals.run_all` first._")
    return "\n".join(lines)


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--results-dir", type=Path, default=Path("data/evals/results"))
    args = parser.parse_args()

    report = render(args.results_dir)
    print(report)

    out = args.results_dir / "report.md"
    out.parent.mkdir(parents=True, exist_ok=True)
    out.write_text(report)
    print(f"\nWrote {out}")


if __name__ == "__main__":
    main()
