# Enterprise Agentic RAG

A production-grade agentic retrieval-augmented generation system for enterprise knowledge bases. Built with LangGraph, Amazon Bedrock, hybrid retrieval, prompt caching, and full observability. Designed to show what enterprise RAG actually looks like beyond a toy demo.

[![CI](https://github.com/tuvya-khatter/enterprise-agentic-rag/actions/workflows/ci.yml/badge.svg)](https://github.com/tuvya-khatter/enterprise-agentic-rag/actions/workflows/ci.yml)
[![Python 3.11+](https://img.shields.io/badge/python-3.11+-blue.svg)](https://www.python.org/downloads/)
[![License: MIT](https://img.shields.io/badge/License-MIT-yellow.svg)](LICENSE)

---

## What this is

Most "RAG demos" are 80 lines of glue code. Real enterprise RAG systems have to solve:

- **Retrieval quality** — pure vector search fails on acronyms, product codes, and exact-match queries
- **Genuine agency** — the LLM should decide how many searches to run, not the pipeline
- **Citations and grounding** — answers must be traceable to specific documents, not hallucinated
- **Multi-step reasoning** — complex questions need multi-hop retrieval driven by the model's own gaps
- **Cost efficiency** — resending the same system prompt and tool schemas on every turn wastes money
- **Evaluation** — how do you know retrieval improved? How do you know the LLM didn't hallucinate?
- **Observability** — which query was slow? Which tool failed? Where does cost come from?
- **Authentication and tenancy** — users should only see documents they have access to

This repo implements all of the above as a reference architecture.

---

## Architecture

```
┌─────────────────────────────────────────────────────────────────┐
│                        FastAPI Gateway                           │
│          (JWT auth, rate limiting, request validation)           │
└───────────────────────────┬─────────────────────────────────────┘
                            │
┌───────────────────────────▼─────────────────────────────────────┐
│                  LangGraph ReAct Agent Loop                      │
│                                                                  │
│   ┌─────────────────────────────────────────────────────────┐   │
│   │                     agent_node                          │   │
│   │   Claude reads full conversation history + tool menu    │   │
│   │   and decides: search again? answer? ask to clarify?    │   │
│   └───────────────┬────────────────────────┬────────────────┘   │
│                   │ tool chosen            │ cited answer        │
│                   ▼                        ▼                     │
│   ┌───────────────────────┐   ┌──────────────────────────────┐  │
│   │   tool_executor_node  │   │        verifier_node         │  │
│   │   runs chosen tool,   │   │  audits every claim against  │  │
│   │   feeds result back   │   │  its cited chunks            │  │
│   └──────────┬────────────┘   └──────┬─────────────┬─────────┘  │
│              │ loop back             │ ungrounded  │ passed /   │
│              └──────► agent_node ◄───┘ claims      │ revised    │
│                     (self-correct)                 ▼            │
│                                                   END           │
└──────────────┬──────────────────────────────────────────────────┘
               │
┌──────────────▼──────────────┐   ┌────────────────────────────────┐
│      Hybrid Retrieval        │   │          Observability          │
│  ┌─────────┐  ┌──────────┐  │   │  ┌──────────┐  ┌───────────┐  │
│  │ Vector  │  │   BM25   │  │   │  │  OTel    │  │ Langfuse  │  │
│  │(Bedrock │  │ (Whoosh) │  │   │  │  Traces  │  │  Traces   │  │
│  │ Titan)  │  │          │  │   │  └──────────┘  └───────────┘  │
│  └────┬────┘  └────┬─────┘  │   │  ┌────────────────────────┐   │
│       └─────┬──────┘        │   │  │  Prometheus Metrics    │   │
│             ▼               │   │  │  (latency, cost, cache) │   │
│      ┌────────────┐         │   │  └────────────────────────┘   │
│      │ RRF + Rank │         │   └────────────────────────────────┘
│      └────────────┘         │
└──────────────┬──────────────┘
               │
     ┌─────────▼──────────┐
     │      Postgres       │
     │  (documents,        │
     │   chunks + vectors, │
     │   ACLs, query logs) │
     └────────────────────┘
```

---

## How the agent actually works

### The ReAct loop

This system uses the **ReAct pattern** (Reason + Act). On each turn, Claude reads the full conversation history — including every prior search and its results — and picks one of three tools:

| Tool | Type | When Claude uses it |
|---|---|---|
| `search_knowledge_base` | Non-terminal | Needs more information. Runs hybrid retrieval + rerank, feeds chunks back into conversation. |
| `answer_directly` | Terminal | Has enough grounded context. Emits final answer with `[N]` citations. Loop ends. |
| `request_clarification` | Terminal | Query is genuinely ambiguous. Asks the user before searching. Loop ends. |

The loop repeats until Claude calls a terminal tool or hits the 5-turn safety cap.

### The groundedness verifier — no answer ships unchecked

Every cited answer passes through a **verifier node** before it leaves the system.
The verifier breaks the answer into factual claims and audits each one against the
chunks it cites:

| Outcome | What happens |
|---|---|
| Every claim supported | Verdict `passed` — the answer ships as-is |
| Unsupported claims, first offence | The agent is sent back with the exact failing claims and told to re-search for evidence or drop them — **self-correction, visible in the agent trace** |
| Unsupported claims, second offence | The claims are stripped from the answer; verdict `revised` lists what was removed |
| Verifier infrastructure failure | Verdict `skipped` — fail open, never block an answer on audit plumbing |

The verdict is returned in the API response's `groundedness` block, logged to
`query_logs.critic_passed`, and counted in the `rag_groundedness_total` Prometheus
metric — so hallucination control is measurable in production, not just claimed.

### Why this is different from a fixed pipeline

The old approach hardwires the execution order: `Planner → Retriever → Synthesizer → Critic`. Every query runs all four nodes regardless of complexity. A question like "What is S3?" takes the same four steps as "Compare the Reliability and Security pillar recommendations across three AWS services."

In this system, Claude decides the execution path at runtime:

```
Simple question:
  Turn 1 — agent: search("What is S3?")
  Turn 2 — tool_executor: returns 5 chunks
  Turn 3 — agent: answer_directly("S3 is Amazon's object storage service [1]...")
  Total: 2 LLM calls

Multi-part question:
  Turn 1 — agent: search("Reliability pillar data storage")
  Turn 2 — tool_executor: returns 5 Reliability chunks
  Turn 3 — agent: search("Security pillar data protection encryption")
  Turn 4 — tool_executor: returns 5 Security chunks
  Turn 5 — agent: answer_directly("Reliability recommends multi-AZ [1][2]... Security requires KMS [6][7]...")
  Total: 3 LLM calls, 2 independent searches, synthesised across both

Ambiguous question:
  Turn 1 — agent: request_clarification("Are you asking about retention, access control, or backups?")
  Total: 1 LLM call
```

Claude adapts the number of searches and the search strategy based on what it finds, not based on what the pipeline tells it to do.

---

## Features

### Retrieval
- **Hybrid search**: Dense (Amazon Bedrock Titan v2 embeddings, 1024-dim) + sparse (BM25) with Reciprocal Rank Fusion
- **Reranking**: Cohere Rerank or local cross-encoder (`ms-marco-MiniLM-L-6-v2`) for top-5 precision
- **Multi-query retrieval**: Agent can search multiple times with targeted sub-queries per distinct topic
- **HNSW index**: Approximate nearest-neighbour search in pgvector for sub-millisecond retrieval
- **Metadata filtering**: ACL-aware retrieval; users see only documents they own or are shared with

### Agentic behaviour
- **ReAct loop**: Claude drives its own execution — chooses tools, number of searches, and when to answer
- **Groundedness verifier**: every cited answer is audited claim-by-claim against its sources; ungrounded claims trigger a self-correction pass, then get stripped
- **Forced reasoning**: Every tool call includes a `reasoning` field; Claude must articulate the gap it is filling before acting
- **Self-directed multi-hop**: Agent issues targeted searches per sub-topic and synthesises across all results
- **Clarification capability**: Agent can stop and ask the user a question when the query is genuinely ambiguous
- **Safety cap**: Hard limit of 5 agent turns prevents runaway loops

### Prompt caching
- **Incremental conversation caching**: cache breakpoints on the system prompt, tool definitions, AND the newest message — each agent turn re-reads the entire previous turn's prefix at 10% price. (System + tools alone are ~820 tokens, *below* Haiku's ~2k minimum cacheable prefix — without the conversation breakpoint the cache never activates. Measured: a 4-search query reads ~24k tokens from cache, cutting its cost ~40%.)
- **Cache telemetry**: Every response includes `cache_write_tokens`, `cache_read_tokens`, and `cache_savings_usd`
- **Correct cost accounting**: Cache writes billed at 1.25× input; cache reads at 0.10× input; savings calculated and logged per request

### Evaluation
- **Retrieval metrics**: Recall@k, MRR, NDCG on labeled question-answer pairs
- **Generation metrics**: Faithfulness (is the answer grounded?), answer relevance, context precision, plus a deterministic keyword hit-rate for cheap regression checks
- **One-command ablation**: `python -m src.evals.run_all --ablate` re-runs retrieval as vector-only, BM25-only, hybrid, and hybrid+rerank — every comparison number in this README is reproducible
- **Golden dataset**: 50 labeled Q/A pairs, committed at `data/evals/golden.jsonl` (labels reference stable document ids, so they survive re-ingestion)

### Observability
- **OpenTelemetry traces**: End-to-end request tracing with per-node span hierarchy
- **Langfuse integration**: LLM-specific observability — token counts and latency per agent turn
- **Prometheus metrics**: `/metrics` endpoint with p50/p95/p99 latency, error rate, token usage, cache hit/miss counters, groundedness verdicts
- **Grafana dashboard**: auto-provisioned by `docker compose up` — latency percentiles, cost per tenant, cache economics, and groundedness pass rate at http://localhost:3000 (`docker/grafana/dashboards/rag-overview.json`)
- **Structured logs**: Every log line is JSON via `structlog` with `request_id`, `tenant_id`, `cache_savings_usd`
- **Audit trail**: Every query + answer + citations + agent trace + cost + groundedness verdict written to `query_logs` in Postgres

### Enterprise features
- **JWT authentication**: Per-user tokens with `tenant_id` and `role` claims
- **Document ACLs**: Row-level access control — `WHERE tenant_id = :t` on every query, plus per-user explicit shares
- **Multi-tenancy**: Isolated document namespaces; a user at `acme-corp` cannot retrieve `globex-corp` chunks
- **Rate limiting**: Per-user and global request caps
- **Token-aware chunking**: Recursive splitter preserving semantic boundaries with 50-token overlap

---

## Quickstart

### Prerequisites
- Python 3.11+
- Docker + Docker Compose
- AWS account with Bedrock access (Claude + Titan embeddings)
- `pip` or `uv` for Python dependencies

### Setup

```bash
# 1. Clone and install
git clone https://github.com/tuvya-khatter/enterprise-agentic-rag.git
cd enterprise-agentic-rag
pip install -e ".[dev]"

# 2. Configure
cp .env.example .env
# Edit .env with your AWS credentials and Bedrock region

# 3. Start infrastructure (Postgres + pgvector, Prometheus, Grafana)
docker compose up -d

# 4. Initialize database
python scripts/init_db.py

# 5. Download the sample corpus (public AWS Well-Architected Framework PDFs)
python scripts/download_samples.py

# 6. Index the sample documents
python scripts/ingest.py --source data/samples/

# 7. Run the API
uvicorn src.api.main:app --reload --port 8000

# 8. Try it
curl -X POST http://localhost:8000/v1/query \
  -H "Authorization: Bearer $(python scripts/make_token.py --user demo)" \
  -H "Content-Type: application/json" \
  -d '{"query": "How should I design for fault tolerance on AWS?"}'

# 9. Watch it in Grafana (dashboard is auto-provisioned)
open http://localhost:3000/d/rag-overview
```

### Web console

With the server running (step 7), open **http://localhost:8000/** for a single-page
"glass-box" console: ask a question and watch the agent's activity in real time — the
searches it runs, the answer with clickable citation chips, the groundedness verdict
(passed / self-corrected / revised), and per-query cost, latency, and cache savings. A
tenant switcher demonstrates isolation (`acme-corp` has no documents, so it returns
"not enough information"). Served by FastAPI, no build step. Dev-only.

<!-- screenshot: docs/console.png -->

### Run evaluations

```bash
# Everything: retrieval + generation, results written to data/evals/results/
python -m src.evals.run_all

# Ablation: vector-only vs BM25-only vs hybrid vs hybrid+rerank comparison table
python -m src.evals.run_all --ablate

# Individually
python -m src.evals.run_retrieval_eval --dataset data/evals/golden.jsonl
python -m src.evals.run_generation_eval --dataset data/evals/golden.jsonl --limit 10

# Render results as a Markdown report
python -m src.evals.report
```

---

## API reference

### POST /v1/query

```json
{
  "query": "What are the design principles of AWS Well-Architected?",
  "session_id": "optional-uuid-for-multi-turn",
  "stream": false,
  "max_tokens": 1024,
  "retrieval": {
    "top_k": 10,
    "rerank": true,
    "filter": {"tenant_id": "acme-corp"}
  }
}
```

**Response:**

```json
{
  "answer": "AWS Well-Architected is based on six pillars: operational excellence [1], security [2], ...",
  "citations": [
    {"id": "1", "chunk_id": "abc123", "document_id": "well-arch-v2", "content": "...", "score": 0.91},
    {"id": "2", "chunk_id": "def456", "document_id": "well-arch-v2", "content": "...", "score": 0.87}
  ],
  "groundedness": {
    "verdict": "passed",
    "claims_total": 6,
    "claims_unsupported": 0,
    "unsupported_claims": [],
    "attempts": 0
  },
  "agent_trace": {
    "tool_calls": [
      {
        "tool_name": "search_knowledge_base",
        "queries": ["AWS Well-Architected design principles pillars"],
        "chunks_found": 5
      },
      {
        "tool_name": "answer_directly",
        "queries": null,
        "chunks_found": null
      }
    ],
    "nodes_executed": ["agent", "tool:search_knowledge_base", "agent"],
    "total_searches": 1,
    "iterations": 2,
    "clarification_needed": null,
    "latency_ms_per_node": {
      "agent": 340,
      "tool:search_knowledge_base": 125
    }
  },
  "metadata": {
    "model": "us.anthropic.claude-haiku-4-5-20251001-v1:0",
    "tokens_in": 150,
    "tokens_out": 312,
    "cache_write_tokens": 820,
    "cache_read_tokens": 0,
    "cache_savings_usd": 0.000000,
    "cost_usd": 0.001504,
    "latency_ms": 890,
    "request_id": "req_abc123"
  }
}
```

On a 3-search query (turns 2 and 3 hit the cache):

```json
"metadata": {
  "tokens_in": 6050,
  "tokens_out": 480,
  "cache_write_tokens": 820,
  "cache_read_tokens": 1640,
  "cache_savings_usd": 0.001182,
  "cost_usd": 0.006694,
  "latency_ms": 3240,
  "request_id": "req_def456"
}
```

**Reading the cache fields:**
- `cache_write_tokens` — tokens written to the prompt cache on this request (first turn only). Billed at 1.25× normal input price.
- `cache_read_tokens` — tokens served from the prompt cache (subsequent turns). Billed at 0.10× normal input price.
- `cache_savings_usd` — how much cheaper the cache reads were vs paying full price for those tokens.

If `cache_read_tokens` is 0 on a multi-turn query, the cache didn't activate (content may be below the minimum prefix size for the model in use).

### POST /v1/ingest

Add a new document to the knowledge base. The system chunks it, embeds each chunk via Bedrock Titan, and stores everything in Postgres.

```json
{
  "document_id": "doc-001",
  "title": "Q4 2025 Engineering Handbook",
  "content": "...",
  "metadata": {"tenant_id": "acme-corp", "visibility": "internal"}
}
```

**Response:**

```json
{"document_id": "a1b2c3...", "chunks_created": 14}
```

### GET /metrics

Prometheus-format metrics. Key metrics:

| Metric | Labels | Description |
|---|---|---|
| `rag_queries_total` | `tenant_id`, `status` | Total queries processed |
| `rag_query_latency_seconds` | `tenant_id` | End-to-end latency histogram (p50/p95/p99) |
| `rag_tokens_total` | `tenant_id`, `direction` | Token counts (`in`, `out`, `cache_write`, `cache_read`) |
| `rag_cost_usd_total` | `tenant_id` | Cumulative cost after cache discounts |
| `rag_groundedness_total` | `tenant_id`, `verdict` | Groundedness audit verdicts (`passed` / `revised` / `skipped`) |

### GET /health

```json
{"status": "healthy", "postgres": "up", "bedrock": "up", "version": "0.1.0"}
```

---

## Evaluation results on AWS Well-Architected sample corpus

Measured on the committed 50-question golden set (`data/evals/golden.jsonl`), document-level
labels, 7-document corpus (2,034 chunks after boilerplate cleaning). Reproduce with
`python -m src.evals.run_all --ablate`.

| Configuration | Recall@10 | MRR | NDCG@10 |
|---|---|---|---|
| vector only | 0.960 | **0.747** | **0.804** |
| bm25 only | 0.900 | 0.605 | 0.681 |
| hybrid (RRF) | **0.980** | 0.658 | 0.743 |
| hybrid + rerank | 0.950 | 0.707 | 0.768 |

**What the ablation actually shows — and why it's the interesting result:** on this corpus,
dense retrieval alone wins, and fusing in BM25 *hurts* MRR. Two reasons:

1. **Ceiling effect.** With only 7 documents and doc-level labels, putting the right document
   in the top 10 chunks is nearly trivial — recall saturates for every configuration and stops
   discriminating. The ranking metrics (MRR/NDCG) are where the differences live.
2. **No lexical anchors.** Hybrid retrieval earns its keep on exact-match tokens — acronyms,
   product codes, error IDs — where embedding similarity is weakest. The golden queries here are
   natural-language paraphrases, which is exactly the territory embeddings are best at, so BM25
   contributes noise rather than signal.

Hybrid retrieval stays in the architecture because enterprise corpora (tickets, product docs,
logs) are full of exact-match tokens where vector-only search demonstrably fails. But the harness
is the point: **the eval falsified the "hybrid always wins" assumption on this corpus instead of
letting the README assert it.** Swap in your own corpus and golden set and re-run the ablation
before deciding — that's what it's for.

### Generation quality (full agent + verifier, LLM-judged)

50 golden questions through the complete pipeline — agent, hybrid retrieval, groundedness
verifier — scored by LLM judges. Reproduce with `python -m src.evals.run_generation_eval
--dataset data/evals/golden.jsonl`.

| Metric | Score |
|---|---|
| Faithfulness (claims supported by cited chunks) | **0.956** |
| Answer relevance | 0.928 |
| Context precision | 0.840 |
| Keyword hit rate (deterministic) | 0.898 |

During the run the verifier passed 44/50 answers outright and triggered **4 live
self-corrections** — the agent was sent back with its unsupported claims, re-searched, and
passed the audit on the second attempt. Zero answers shipped with claims the audit rejected.

These numbers came out of an eval-driven debugging loop, which is the workflow the harness
exists to enable: the first full run scored faithfulness ~0.3, and chasing that surfaced three
real defects — unanswered parallel `tool_use` blocks (API protocol violation), PDF boilerplate
polluting chunks at ingestion, and the audit judging answers against 200-char citation stubs
instead of full chunks. Fixing them took faithfulness from 0.3 → 0.956, measurably.

---

## Cost breakdown per query (Claude Haiku 4.5 + Titan embeddings)

### Turn-level cost (what each agent turn costs)

| Component | Tokens | Rate | Cost |
|---|---|---|---|
| Embed query (Titan v2) | — | — | $0.0001 |
| Hybrid retrieval + rerank | — | $0 (local) | $0.0000 |
| **Turn 1** — agent call (cache write: 820 tok, new input: ~50 tok) | 870 | mixed | $0.0008 |
| **Turn 2+** — agent call (cache read: 820 tok, new input: ~2,000 tok) | 2,820 | mixed | $0.0018 |

### Full request cost by query complexity

| Query type | Turns | LLM calls | Est. cost w/ caching |
|---|---|---|---|
| Simple (1 search) | 2 | 2 | ~$0.0024 |
| Medium (2 searches) | 4 | 3 | ~$0.0042 |
| Complex (3 searches) | 6 | 4 | ~$0.0067 |

### Cache pricing breakdown (Haiku, $0.80/1M input)

| Token type | Price | vs normal |
|---|---|---|
| Normal input | $0.80/1M | baseline |
| Cache write | $1.00/1M | +25% (to store) |
| Cache read | $0.08/1M | −90% (to retrieve) |
| Output | $4.00/1M | always full price |

At 1M queries/month with average 2 cache-read turns per query: **~$1,600/month saved** vs resending the full system prompt and tool schemas each turn.

---

## What this demonstrates

This is a reference implementation for production-grade enterprise RAG. Four core decisions, each with a concrete reason:

**1. Retrieval strategy is an empirical question — so measure it**
Hybrid (dense + BM25) is the standard enterprise answer because keyword search handles acronyms, product codes, and exact-match queries that embedding similarity misses. But the ablation harness showed that on *this* corpus — small, with paraphrase-style queries — dense-only actually ranks better (MRR 0.815 vs 0.725). The architecture keeps hybrid; the eval keeps it honest. Run `run_all --ablate` on your own corpus before assuming.

**2. ReAct agent beats a fixed pipeline**
A hardwired pipeline runs the same steps for every query regardless of complexity. The ReAct loop lets the model adapt — 1 search for simple questions, 3 for multi-part ones, and a clarification request when the question is ambiguous. The model's reasoning is visible in `agent_trace.tool_calls[*].reasoning` on every response.

**3. Prompt caching is non-optional at scale**
Every agent turn resends the same system prompt (~300 tokens) and tool definitions (~500 tokens). Without caching, a 3-turn query pays for those 820 tokens three times. With caching, turns 2 and 3 pay 10% of that. The implementation is four lines of code changes to `invoke_with_tools`; the savings compound with query volume.

**4. Evals are the product**
Without a test harness, you can't tell if a change to chunking, retrieval, or prompting helped or hurt. The 50-question golden dataset with Recall@k, MRR, NDCG, and RAGAS-style metrics makes every change measurable — and `run_all --ablate` regenerates the comparison table above in one command. Observability (OTel + Prometheus + Grafana + structured logs) does the same for production traffic.

**5. No answer ships unchecked**
LLMs hallucinate; enterprise systems can't. The verifier audits every cited answer claim-by-claim against its sources before it leaves the system — unsupported claims trigger a visible self-correction pass, and what can't be grounded gets stripped. The pass rate is a first-class production metric (`rag_groundedness_total`), not a hope.

---

## Project structure

```
src/
├── agents/
│   ├── graph.py        # LangGraph ReAct loop (agent ↔ tool_executor ↔ verifier)
│   ├── nodes.py        # agent_node, tool_executor_node, should_continue
│   ├── verifier.py     # groundedness audit + self-correction loop
│   ├── tools.py        # TOOL_DEFINITIONS schema + ToolExecutor class
│   ├── llm.py          # Bedrock client with tool use + prompt caching
│   └── state.py        # AgentState TypedDict
├── retrieval/
│   ├── hybrid.py       # Dense + BM25 + RRF
│   ├── rerank.py       # Cohere / cross-encoder reranker
│   ├── embeddings.py   # Bedrock Titan v2 client
│   └── chunking.py     # Token-aware recursive splitter
├── api/
│   ├── main.py         # FastAPI endpoints + Prometheus instrumentation
│   └── schemas.py      # Pydantic request/response models
├── auth/
│   └── jwt.py          # JWT issue + verify + FastAPI dependency
├── observability/
│   └── telemetry.py    # OTel tracing + Prometheus counters
├── storage/
│   ├── models.py       # SQLAlchemy: User, Document, Chunk, QueryLog, DocumentACL
│   └── db.py           # Session factory
└── evals/
    ├── golden_dataset.py
    ├── run_retrieval_eval.py   # Recall@k, MRR, NDCG (chunk- or doc-level labels)
    ├── run_generation_eval.py  # faithfulness, relevance, context precision (LLM judges)
    ├── run_all.py              # full suite + --ablate comparison table
    └── report.py               # render results as Markdown
```

---

## Built by

Tuvya Khatter — UMass Amherst CS & Math '26. This project applies patterns from production work at Comprinno Technologies (Amazon Bedrock voicebot) to the enterprise RAG domain. Read more at [tuvyakhatter.com](https://tuvyakhatter.com) or reach me at tuvya.khatter@gmail.com.

## License

MIT
