"""Shared state schema for the LangGraph ReAct agent."""
from typing import Any, TypedDict


class AgentState(TypedDict, total=False):
    # ── Inputs ────────────────────────────────────────────────────────────────
    query: str
    tenant_id: str
    user_id: str
    session_id: str | None

    # ── ReAct conversation ────────────────────────────────────────────────────
    # Full message history passed to Claude on every agent turn.
    # Format follows the Anthropic messages API:
    #   {"role": "user",      "content": "..."}
    #   {"role": "assistant", "content": [content_block, ...]}
    #   {"role": "user",      "content": [{"type": "tool_result", ...}]}
    messages: list[dict[str, Any]]

    # ── Pending tool dispatch ─────────────────────────────────────────────────
    # Set by agent_node when Claude picks tools. Claude may emit SEVERAL tool_use
    # blocks in one turn (parallel tool calls); the protocol requires a tool_result
    # for every block id, so we track them all: [{"name", "input", "id"}, ...]
    pending_tools: list[dict[str, Any]]

    # ── Accumulated retrieval ─────────────────────────────────────────────────
    # All chunks retrieved across every search_knowledge_base call this turn.
    # Deduplicated by chunk_id. Used to build citations in the final answer.
    all_retrieved_chunks: list[dict[str, Any]]

    # ── Final outputs ─────────────────────────────────────────────────────────
    answer: str
    citations: list[dict[str, Any]]
    clarification_needed: str | None   # set when agent calls request_clarification

    # ── Control ───────────────────────────────────────────────────────────────
    is_done: bool      # True when agent calls answer_directly or request_clarification
    iteration: int     # number of agent turns taken (each turn = one Claude call)

    # ── Groundedness verification ─────────────────────────────────────────────
    # groundedness: final audit report set by verifier_node —
    #   {verdict: passed|revised|skipped, claims_total, claims_unsupported,
    #    unsupported_claims, attempts}
    #   Unset while the verifier is still sending the agent back to self-correct.
    # verifier_attempts: how many times the verifier has bounced the answer back.
    groundedness: dict[str, Any]
    verifier_attempts: int

    # ── Telemetry ─────────────────────────────────────────────────────────────
    nodes_executed: list[str]
    tokens_in: int
    tokens_out: int
    latency_ms_per_node: dict[str, int]

    # ── Cache telemetry ───────────────────────────────────────────────────────
    # Accumulated across all agent turns in a single request.
    # cache_write_tokens: tokens written to cache (turn 1 or cache miss) — billed at 1.25× input
    # cache_read_tokens:  tokens read from cache (turns 2+, cache hit)   — billed at 0.10× input
    cache_write_tokens: int
    cache_read_tokens: int
