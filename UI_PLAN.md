# Build plan: "Glass-box console" web UI

A single-page UI for the enterprise-agentic-rag API. **Read this whole file before writing any code.** It is self-contained — you do not need any other context to build this.

## The one design rule

This must NOT look like a generic RAG chatbot. The differentiators of this project are the invisible plumbing: the agent choosing its own retrieval strategy, the groundedness audit, per-request cost accounting, tenant isolation. **The UI's job is to make that plumbing visible.** Every decision below serves that rule. If you're tempted to add chat bubbles, avatars, or a message history sidebar — don't. It's a console, not a chatbot.

## What exists already (do not modify)

- FastAPI app at `src/api/main.py`, serving `POST /v1/query` (JWT-auth), `GET /health`, `GET /metrics`.
- The agent takes **15–35 seconds** per query. The API is synchronous — no streaming. Do not add streaming/SSE; that is explicitly out of scope.
- Auth: `src/auth/jwt.py` (`create_access_token`), user rows in Postgres (see `scripts/make_token.py` for the get-or-create pattern — `query_logs.user_id` is a FK, so tokens must reference real user rows).
- Config: `config/settings.py` (`get_settings()`, has `app_env`).
- Run server: `./.venv/bin/python -m uvicorn src.api.main:app --port 8000` (Docker Postgres must be up: `docker compose up -d`).
- Tests: `./.venv/bin/python -m pytest tests -q` (56 passing — keep them passing). Lint: `./.venv/bin/ruff check src tests scripts`.

### Exact response shape of POST /v1/query (do not guess field names)

```json
{
  "answer": "You should test recovery procedures because [2][3] ...",
  "citations": [
    {"id": "1", "chunk_id": "abc", "document_id": "uuid", "content": "first 200 chars…", "score": 0.91}
  ],
  "groundedness": {
    "verdict": "passed",            // "passed" | "revised" | "skipped" — or the whole object is null
    "claims_total": 13,
    "claims_unsupported": 0,
    "unsupported_claims": [],
    "attempts": 0                    // >0 means the verifier sent the agent back to self-correct
  },
  "agent_trace": {
    "tool_calls": [
      {"tool_name": "search_knowledge_base", "queries": ["q1", "q2"], "chunks_found": null},
      {"tool_name": "answer_directly", "queries": null, "chunks_found": null}
    ],
    "nodes_executed": ["agent", "tool:search_knowledge_base", "agent", "verifier"],
    "total_searches": 1,
    "iterations": 2,
    "clarification_needed": null,    // string when the agent asked a question instead
    "latency_ms_per_node": {"agent": 1530, "tool:search_knowledge_base": 324, "verifier": 2100}
  },
  "metadata": {
    "model": "us.anthropic.claude-haiku-4-5-20251001-v1:0",
    "tokens_in": 4470, "tokens_out": 1075,
    "cache_write_tokens": 3200, "cache_read_tokens": 24448,
    "cache_savings_usd": 0.017603, "cost_usd": 0.0127,
    "latency_ms": 21195, "request_id": "req_72ad24cb17b3"
  }
}
```

`groundedness` is `null` when the agent asked for clarification or hit its iteration cap.

## Step 1 — Demo-token endpoint (backend, ~30 lines)

The UI needs a JWT but must not embed secrets. Add to `src/api/main.py`:

```
GET /v1/demo-token?tenant=default   →   {"token": "<jwt>", "tenant": "default"}
```

- **Gate it:** if `settings.app_env != "development"`, raise `HTTPException(404)`. Add a comment saying this endpoint exists for the local demo UI only.
- Get-or-create a `User` row with email `f"demo@{tenant}.local"` (copy the pattern from `scripts/make_token.py::main`), then `create_access_token(user_id=str(user.id), tenant_id=tenant)`.
- Validate tenant against `^[a-z0-9-]{1,32}$`; 422 otherwise.

## Step 2 — Serve the static page

- Create directory `src/api/static/` containing a single `index.html` (all CSS and JS inline in that one file — **no build step, no npm, no frameworks, no CDN imports**).
- In `main.py`: serve it at `GET /` with `FileResponse(Path(__file__).parent / "static" / "index.html")`. Same origin as the API → **no CORS config needed; do not add CORS middleware.**

## Step 3 — The page

### Layout (two columns, fixed header)

```
┌──────────────────────────────────────────────────────────────┐
│  ENTERPRISE AGENTIC RAG        tenant [default ▾]  ⚡Grafana │  header
├───────────────────────────────┬──────────────────────────────┤
│  ASK                          │  AGENT ACTIVITY              │
│  [question input........] [→] │  (empty state: "run a query  │
│                               │   to watch the agent think") │
│  ANSWER                       │   🔍 searched: "..." (2 q)   │
│  rendered answer text with    │   🔍 searched: "..."         │
│  [1][2] citation chips        │   ✍ drafted answer           │
│                               │   🛡 audit: 13 claims → PASS │
│  SOURCES (collapsed list)     │  ──────────────────────────  │
│  [1] chunk preview…           │  cost $0.0127 · 21.2s        │
│  [2] chunk preview…           │  4,470 in / 1,075 out        │
│                               │  24,448 cached · saved $0.018│
└───────────────────────────────┴──────────────────────────────┘
```

### Style

Dark, terminal-adjacent, monospace. Use exactly this palette (CSS variables at the top of the stylesheet):

```css
--bg:#0a0a12; --panel:#11111c; --text:#ececf2; --muted:#8b8b9c;
--border:#1f1f2c; --accent:#6d8bff; --green:#4ade80; --yellow:#fbbf24; --red:#f87171;
font-family: 'JetBrains Mono', ui-monospace, monospace;   /* load from Google Fonts <link> — that's the only external resource allowed */
```

Flat surfaces, 1px borders, 6px radius, no shadows/gradients/animations except the ones specified below. Both panels scroll independently. Minimum sensible width 1100px; don't bother with mobile.

### Behavior — the request lifecycle

1. User types a question (or clicks one of 3 example-question chips — see below), presses Enter or →.
2. UI fetches the demo token for the selected tenant (cache it per tenant for the session), then `POST /v1/query` with `Authorization: Bearer <token>`. Set no fetch timeout (queries take up to ~40s).
3. **While waiting** the activity panel shows an indeterminate "thinking" sequence: a pulsing line cycling through `agent reasoning…` → `searching knowledge base…` → `auditing answer…` on a ~6s cycle. Label the panel header `LIVE` with a pulsing dot. (This is a waiting indicator, not fake data — no fabricated queries or counts.)
4. **On response — trace replay.** Clear the waiting state, then render the real trace as a timeline, appearing item by item (~400ms stagger, CSS fade-in):
   - For each entry in `agent_trace.tool_calls`:
     - `search_knowledge_base` → `🔍 searched: "<first query>"` plus `+N more` if multiple queries.
     - `answer_directly` → `✍ drafted answer with citations`
     - `request_clarification` → `❓ asked for clarification`
   - Then the audit line from `groundedness`:
     - `passed` → `🛡 groundedness audit: N claims → ` + **PASSED** badge (green)
     - `revised` → **REVISED** badge (yellow) + list `unsupported_claims` (strikethrough, small)
     - `attempts > 0` → insert an extra timeline item BEFORE the audit line: `⟲ audit rejected N claims → agent re-searched` (yellow) — this is the self-correction moment, make it visually loud
     - `skipped` → **SKIPPED** badge (gray)
     - `groundedness === null` → **NOT AUDITED** badge (gray)
   - Footer strip fed from `metadata`: `cost $X · Y s · A in / B out · C cached` and, if `cache_read_tokens > 0`, `· saved $Z via cache` in green.
5. **Answer rendering** (left panel): the answer is plain text with inline `[1]`, `[2]` markers. Replace each `[N]` with a clickable chip (accent color). Clicking a chip expands/scrolls to source N in the SOURCES list below the answer. Render newlines as paragraphs; also handle `**bold**` and lines starting with `## ` (the model emits light markdown) — a ~10-line converter is fine, do not import a markdown library. Escape all HTML from the API before inserting into the DOM (`textContent`-based escaping) — answers must never be injected as raw HTML.
6. **Sources list**: one row per citation — `[N]` chip, `content` preview, `score` right-aligned muted. Collapsed to 3 rows with a "show all" toggle.
7. **Clarification case**: if `agent_trace.clarification_needed` is set, style the answer as a question back to the user (accent left border) and put the text into the input box placeholder so they can refine.
8. **Error handling**: non-200 → red banner in the answer panel with status + `detail` from the body; fetch failure → "is the server running? `uvicorn src.api.main:app --port 8000`". Never leave the LIVE state spinning after a failure.

### Header details

- Tenant dropdown with options `default` and `acme-corp` (hardcoded). Switching tenants clears the current answer/trace. (Why acme-corp exists: it has no documents, so it demos multi-tenant isolation — the agent finds nothing. Put a tooltip on the dropdown: "acme-corp has no documents — demonstrates tenant isolation".)
- `⚡ Grafana` button → opens `http://localhost:3000/d/rag-overview` in a new tab.
- Three example-question chips under the input: `Why should you test recovery procedures?` · `What are best practices for managing credentials and secrets?` · `Compare the Reliability and Security pillars on protecting data.`

## Step 4 — Tests

Add `tests/integration/test_demo_token.py` (follow the fixture pattern in `tests/integration/test_api.py` — it overrides `get_db` and mocks where needed):

1. `GET /v1/demo-token?tenant=default` returns 200 + a token that `decode_token` accepts, when `app_env` is development.
2. Returns 404 when `app_env` is not development (monkeypatch the settings object's `app_env`).
3. Bad tenant string (`"UPPER CASE!"`) → 422.
4. `GET /` returns 200 with `text/html` content type.

Run the full suite and lint; both must be clean:

```
./.venv/bin/python -m pytest tests -q
./.venv/bin/ruff check src tests scripts
```

## Step 5 — Manual verification (do this, don't skip)

1. `docker compose up -d`, then start uvicorn, open `http://localhost:8000/`.
2. Run example question 1 → answer with citation chips, trace replay, green PASSED badge, cost strip populated.
3. Click a `[2]` chip → source 2 highlights.
4. Switch tenant to `acme-corp`, ask the same question → "don't have enough information" answer; trace shows searches with no useful results. Isolation works.
5. Ask "What are best practices for managing credentials and secrets?" a few times — you're hoping to catch a yellow `⟲ self-correction` timeline item (it's probabilistic; the layout must handle it whenever it occurs).
6. Check the browser console: zero errors.

## Definition of done

- [ ] One new file `src/api/static/index.html`; `main.py` gains only the `/` route and `/v1/demo-token`; no other source files touched
- [ ] No frameworks, no build step, no CORS middleware, no streaming
- [ ] All 4 new tests pass; full suite + ruff clean
- [ ] The five manual checks above pass
- [ ] README: add a "Web console" subsection under Quickstart (3 lines: start server, open `localhost:8000`, screenshot placeholder)

## Explicitly out of scope (do not build)

Streaming/SSE, conversation history, multi-turn chat, auth UI/login, mobile layout, dark/light toggle, React/Vue/Svelte, websockets, new Python dependencies.
