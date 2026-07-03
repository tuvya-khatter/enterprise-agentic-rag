"""One-command demo: query the running API and pretty-print the full response.

    python scripts/demo.py "How should I design for fault tolerance on AWS?"
    python scripts/demo.py --tenant acme-corp "What are the six pillars?"   # tenant isolation demo
"""
import argparse
import sys
from pathlib import Path

# Allow running directly (`python scripts/demo.py`) without installing the package
sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

import httpx

from src.auth.jwt import create_access_token
from src.storage.db import SessionLocal
from src.storage.models import User

BOLD, DIM, RESET = "\033[1m", "\033[2m", "\033[0m"
GREEN, YELLOW, RED, CYAN = "\033[32m", "\033[33m", "\033[31m", "\033[36m"

VERDICT_COLOR = {"passed": GREEN, "revised": YELLOW, "skipped": DIM, None: RED}


def get_token(tenant: str) -> str:
    """Mint a JWT for a real user row (query_logs.user_id is a foreign key)."""
    db = SessionLocal()
    email = f"demo@{tenant}.local"
    user = db.query(User).filter_by(email=email).first()
    if user is None:
        user = User(email=email, tenant_id=tenant, role="user")
        db.add(user)
        db.commit()
    user_id = str(user.id)
    db.close()
    return create_access_token(user_id=user_id, tenant_id=tenant)


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("query")
    parser.add_argument("--tenant", default="default")
    parser.add_argument("--url", default="http://localhost:8000")
    args = parser.parse_args()

    print(f"\n{BOLD}{CYAN}▶ query{RESET}  {args.query}   {DIM}(tenant: {args.tenant}){RESET}\n")

    resp = httpx.post(
        f"{args.url}/v1/query",
        headers={"Authorization": f"Bearer {get_token(args.tenant)}"},
        json={"query": args.query},
        timeout=120,
    )
    resp.raise_for_status()
    r = resp.json()

    print(f"{BOLD}answer{RESET}")
    print(r["answer"].strip() or f"{DIM}(no answer){RESET}")

    g = r.get("groundedness")
    verdict = g["verdict"] if g else None
    color = VERDICT_COLOR.get(verdict, RED)
    print(f"\n{BOLD}groundedness{RESET}  {color}{BOLD}{verdict or 'not audited'}{RESET}", end="")
    if g:
        print(f"  {DIM}({g['claims_total']} claims audited, "
              f"{g['claims_unsupported']} unsupported, "
              f"{g['attempts']} self-correction{'s' if g['attempts'] != 1 else ''}){RESET}")
    else:
        print()

    trace = r["agent_trace"]
    steps = " → ".join(
        t["tool_name"] + (f"({len(t['queries'])}q)" if t.get("queries") else "")
        for t in trace["tool_calls"]
    )
    print(f"{BOLD}agent trace{RESET}   {steps or '(none)'}")
    print(f"{BOLD}citations{RESET}     {len(r['citations'])} chunks cited")

    m = r["metadata"]
    saved = f" · saved ${m['cache_savings_usd']:.4f} via cache" if m["cache_read_tokens"] else ""
    print(
        f"{BOLD}cost{RESET}          ${m['cost_usd']:.4f} · {m['latency_ms']:,} ms · "
        f"{m['tokens_in']:,} in / {m['tokens_out']:,} out · "
        f"{m['cache_read_tokens']:,} cached{saved}"
    )
    print(f"{DIM}request {m['request_id']} · {m['model']}{RESET}\n")


if __name__ == "__main__":
    main()
