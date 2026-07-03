"""Download the public AWS Well-Architected Framework PDFs used as the sample corpus.

These are the documents the golden dataset (data/evals/golden.jsonl) is labeled
against. Run this before scripts/ingest.py:

    python scripts/download_samples.py
    python scripts/ingest.py --source data/samples/
"""
import argparse
import sys
import urllib.request
from pathlib import Path

# Stable public URLs for the AWS Well-Architected Framework whitepapers.
# The file stem (e.g. "wellarchitected-security-pillar") becomes the document
# external_id at ingestion time, which is what golden.jsonl labels reference.
SAMPLE_DOCS = {
    "wellarchitected-framework": (
        "https://docs.aws.amazon.com/wellarchitected/latest/framework/"
        "wellarchitected-framework.pdf"
    ),
    "wellarchitected-operational-excellence-pillar": (
        "https://docs.aws.amazon.com/wellarchitected/latest/operational-excellence-pillar/"
        "wellarchitected-operational-excellence-pillar.pdf"
    ),
    "wellarchitected-security-pillar": (
        "https://docs.aws.amazon.com/wellarchitected/latest/security-pillar/"
        "wellarchitected-security-pillar.pdf"
    ),
    "wellarchitected-reliability-pillar": (
        "https://docs.aws.amazon.com/wellarchitected/latest/reliability-pillar/"
        "wellarchitected-reliability-pillar.pdf"
    ),
    "wellarchitected-performance-efficiency-pillar": (
        "https://docs.aws.amazon.com/wellarchitected/latest/performance-efficiency-pillar/"
        "wellarchitected-performance-efficiency-pillar.pdf"
    ),
    "wellarchitected-cost-optimization-pillar": (
        "https://docs.aws.amazon.com/wellarchitected/latest/cost-optimization-pillar/"
        "wellarchitected-cost-optimization-pillar.pdf"
    ),
    "wellarchitected-sustainability-pillar": (
        "https://docs.aws.amazon.com/wellarchitected/latest/sustainability-pillar/"
        "wellarchitected-sustainability-pillar.pdf"
    ),
}


def download(url: str, dest: Path) -> int:
    """Download url to dest. Returns bytes written."""
    req = urllib.request.Request(url, headers={"User-Agent": "Mozilla/5.0"})
    with urllib.request.urlopen(req, timeout=60) as resp, dest.open("wb") as out:
        data = resp.read()
        out.write(data)
    return len(data)


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--dest", type=Path, default=Path("data/samples"))
    parser.add_argument("--force", action="store_true", help="Re-download existing files")
    args = parser.parse_args()

    args.dest.mkdir(parents=True, exist_ok=True)

    failed = []
    for stem, url in SAMPLE_DOCS.items():
        dest = args.dest / f"{stem}.pdf"
        if dest.exists() and not args.force:
            print(f"  exists   {dest.name} (use --force to re-download)")
            continue
        try:
            size = download(url, dest)
            print(f"  fetched  {dest.name} ({size / 1_000_000:.1f} MB)")
        except Exception as exc:
            failed.append(stem)
            print(f"  failed   {dest.name}: {exc}", file=sys.stderr)

    if failed:
        print(f"\n{len(failed)} download(s) failed: {', '.join(failed)}", file=sys.stderr)
        sys.exit(1)
    print(f"\nDone. Ingest with: python scripts/ingest.py --source {args.dest}/")


if __name__ == "__main__":
    main()
