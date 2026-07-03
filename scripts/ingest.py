"""Bulk-ingest documents from a directory into the RAG index."""
import argparse
import sys
from pathlib import Path
from uuid import UUID

# Allow running directly (`python scripts/ingest.py`) without installing the package
sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

from pypdf import PdfReader
from sqlalchemy.orm import Session

from src.retrieval.chunking import Chunker
from src.retrieval.embeddings import BedrockEmbeddings
from src.storage.db import SessionLocal
from src.storage.models import Chunk, Document, User


def read_pdf(path: Path) -> str:
    """Extract PDF text, dropping running headers/footers and page numbers.

    Raw extraction glues boilerplate ("64 Security Pillar AWS Well-Architected
    Framework") into every chunk, which wrecks retrieval precision and gives the
    generator nothing to ground on. Any short line that repeats across many pages
    is boilerplate by definition — count line frequency and drop the repeaters.
    """
    reader = PdfReader(str(path))
    pages = [(page.extract_text() or "").splitlines() for page in reader.pages]

    freq: dict[str, int] = {}
    for lines in pages:
        for line in {ln.strip() for ln in lines if ln.strip()}:
            freq[line] = freq.get(line, 0) + 1

    min_repeats = max(5, len(pages) // 10)  # "many pages" scales with doc length
    boilerplate = {
        line for line, n in freq.items() if n >= min_repeats and len(line) < 80
    }

    cleaned_pages = []
    for lines in pages:
        kept = [
            ln for ln in lines
            if ln.strip() and ln.strip() not in boilerplate and not ln.strip().isdigit()
        ]
        cleaned_pages.append("\n".join(kept))
    return "\n\n".join(cleaned_pages)


def read_text(path: Path) -> str:
    return path.read_text(encoding="utf-8", errors="ignore")


def get_or_create_owner(db: Session, tenant_id: str) -> UUID:
    """Return the id of a system user to own bulk-imported docs.

    documents.owner_id is a foreign key to users.id, so bulk import needs a real
    user row rather than a random UUID. We reuse one deterministic system user
    per tenant, creating it on first run.
    """
    email = f"bulk-import@{tenant_id}.system"
    user = db.query(User).filter_by(email=email).first()
    if user is None:
        user = User(email=email, tenant_id=tenant_id, role="admin")
        db.add(user)
        db.commit()
    return user.id


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--source", type=Path, required=True)
    parser.add_argument("--tenant", default="default")
    args = parser.parse_args()

    if not args.source.exists():
        print(f"Source not found: {args.source}", file=sys.stderr)
        sys.exit(1)

    db = SessionLocal()
    chunker = Chunker()
    embedder = BedrockEmbeddings()
    owner_id = get_or_create_owner(db, args.tenant)

    files = list(args.source.rglob("*.pdf")) + list(args.source.rglob("*.txt")) + list(args.source.rglob("*.md"))
    print(f"Found {len(files)} files.")

    for f in files:
        try:
            content = read_pdf(f) if f.suffix.lower() == ".pdf" else read_text(f)
            if not content.strip():
                continue

            chunks_text = chunker.split(content)
            embeddings = embedder.embed_documents(chunks_text)

            doc = Document(
                tenant_id=args.tenant,
                external_id=f.stem,
                title=f.name,
                source_uri=str(f),
                owner_id=owner_id,
            )
            db.add(doc)
            db.flush()

            for pos, (chunk_text, emb) in enumerate(zip(chunks_text, embeddings, strict=True)):
                db.add(
                    Chunk(
                        document_id=doc.id,
                        tenant_id=args.tenant,
                        position=pos,
                        content=chunk_text,
                        embedding=emb,
                        token_count=len(chunk_text) // 4,
                    )
                )
            db.commit()
            print(f"  ingested {f.name}: {len(chunks_text)} chunks")
        except Exception as exc:
            db.rollback()
            print(f"  failed {f.name}: {exc}", file=sys.stderr)

    db.close()
    print("Done.")


if __name__ == "__main__":
    main()
