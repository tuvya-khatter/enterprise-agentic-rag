"""CLI to issue a JWT for testing.

Creates (or reuses) a real row in the users table for the requested user —
query_logs.user_id is a foreign key, so a token minted for a nonexistent user
would 500 on the audit-log write.
"""
import argparse
import sys
from pathlib import Path

# Allow running directly (`python scripts/make_token.py`) without installing the package
sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

from src.auth.jwt import create_access_token
from src.storage.db import SessionLocal
from src.storage.models import User


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--user", default="demo-user")
    parser.add_argument("--tenant", default="default")
    parser.add_argument("--role", default="user")
    args = parser.parse_args()

    db = SessionLocal()
    email = f"{args.user}@{args.tenant}.local"
    user = db.query(User).filter_by(email=email).first()
    if user is None:
        user = User(email=email, tenant_id=args.tenant, role=args.role)
        db.add(user)
        db.commit()
    user_id = str(user.id)
    db.close()

    token = create_access_token(user_id=user_id, tenant_id=args.tenant, role=args.role)
    print(token)


if __name__ == "__main__":
    main()
