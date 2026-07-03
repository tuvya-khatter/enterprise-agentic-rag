"""Groundedness verifier — the answer never leaves the system unchecked.

After the agent calls answer_directly, this node audits the answer against the
chunks it cites, claim by claim:

  all claims supported     → verdict "passed", answer ships as-is
  unsupported claims found → first time: the agent is sent back with the list of
                             failing claims and told to re-search or revise
                             ("self-correction" — visible in the agent trace)
                             second time: unsupported claims are stripped from
                             the answer, verdict "revised"
  judge output unparseable → verdict "skipped" (fail open, logged — never block
                             an answer on verifier infrastructure failure)

The verdict and per-claim audit are returned to the caller in the API response's
`groundedness` block and logged to query_logs.critic_passed.
"""
import json
import re
import time
from typing import Any

import structlog

from src.agents.llm import BedrockLLM
from src.agents.state import AgentState

logger = structlog.get_logger()

# One retry maximum: verify → (fail) → agent re-searches → verify → strip & ship.
MAX_VERIFIER_ATTEMPTS = 1

VERIFIER_SYSTEM = (
    "You are a strict groundedness auditor for a retrieval-augmented QA system. "
    "You check whether every factual claim in an answer is supported by the source "
    "chunks it cites. Respond with ONLY a JSON object — no prose, no markdown fences."
)

VERIFIER_PROMPT = """Audit this answer against its source chunks.

Break the answer into its factual claims. For each claim, decide whether it is
supported by at least one of the chunks below. A claim is supported only if a
chunk states it or directly entails it — background knowledge does not count.

ANSWER:
{answer}

SOURCE CHUNKS:
{chunks}

Return JSON:
{{"claims": [{{"claim": "<short restatement>", "supported": true/false}}]}}"""

REVISE_PROMPT = """Rewrite this answer, removing ONLY the unsupported claims listed below.
Keep every supported claim and its [N] citations intact. Do not add new information.
If removing the claims leaves the question only partially answered, say so plainly.

ANSWER:
{answer}

UNSUPPORTED CLAIMS TO REMOVE:
{unsupported}

Return only the rewritten answer text."""


def verifier_node(state: AgentState, llm: BedrockLLM) -> AgentState:
    """Audit the final answer against its citations. Route via verifier_route."""
    t0 = time.perf_counter()
    tin_total, tout_total = 0, 0

    answer = state.get("answer", "")
    # Audit against the FULL text of every retrieved chunk — NOT state["citations"],
    # which truncates content to 200 chars for compact API responses. Auditing
    # against truncated snippets flags well-grounded claims as unsupported.
    chunks = state.get("all_retrieved_chunks", [])
    chunks_text = "\n\n".join(
        f"[{i + 1}] {c['content']}" for i, c in enumerate(chunks)
    )

    try:
        text, tin, tout = llm.invoke(
            VERIFIER_SYSTEM,
            VERIFIER_PROMPT.format(answer=answer, chunks=chunks_text),
        )
        tin_total, tout_total = tin, tout
        claims = _parse_claims(text)
    except Exception as exc:
        # Fail open: verifier infrastructure must never block an answer
        logger.warning("verifier_failed_open", error=str(exc))
        claims = None

    if claims is None:
        state["groundedness"] = _report("skipped", [], 0, state)
        _record_verifier(state, t0, tin_total, tout_total)
        return state

    unsupported = [c["claim"] for c in claims if not c.get("supported", False)]

    if not unsupported:
        state["groundedness"] = _report("passed", [], len(claims), state)
        logger.info("verifier_passed", claims_total=len(claims))

    elif state.get("verifier_attempts", 0) < MAX_VERIFIER_ATTEMPTS:
        # First failure → send the agent back with the failing claims.
        # This is the self-correction loop: it shows up in the agent trace.
        state["verifier_attempts"] = state.get("verifier_attempts", 0) + 1
        state["is_done"] = False

        # Protocol requirement: the last assistant message ended in tool_use
        # (answer_directly). Every tool_use id must get a tool_result in the next
        # user message, BEFORE any text — otherwise Bedrock rejects the request.
        feedback: list[dict[str, Any]] = [
            {
                "type": "tool_result",
                "tool_use_id": block["id"],
                "content": json.dumps({"status": "answer_rejected_by_groundedness_audit"}),
            }
            for block in state["messages"][-1].get("content", [])
            if isinstance(block, dict) and block.get("type") == "tool_use"
        ]
        feedback.append(
            {
                "type": "text",
                "text": (
                    "GROUNDEDNESS CHECK FAILED. These claims in your answer are not "
                    "supported by the chunks you cited:\n"
                    + "\n".join(f"- {c}" for c in unsupported)
                    + "\n\nEither call search_knowledge_base to find supporting evidence, "
                    "or call answer_directly again without the unsupported claims."
                ),
            }
        )
        state["messages"].append({"role": "user", "content": feedback})
        logger.info(
            "verifier_retry",
            claims_total=len(claims),
            claims_unsupported=len(unsupported),
        )

    else:
        # Second failure → strip the unsupported claims and ship what survives.
        try:
            revised, tin, tout = llm.invoke(
                VERIFIER_SYSTEM,
                REVISE_PROMPT.format(
                    answer=answer, unsupported="\n".join(f"- {c}" for c in unsupported)
                ),
            )
            tin_total += tin
            tout_total += tout
            state["answer"] = revised.strip()
            state["groundedness"] = _report("revised", unsupported, len(claims), state)
            logger.info("verifier_revised", claims_removed=len(unsupported))
        except Exception as exc:
            logger.warning("verifier_revise_failed_open", error=str(exc))
            state["groundedness"] = _report("skipped", unsupported, len(claims), state)

    _record_verifier(state, t0, tin_total, tout_total)
    return state


def verifier_route(state: AgentState) -> str:
    """After verifier_node: back to the agent for self-correction, or finish."""
    return "end" if state.get("groundedness") else "revise"


def _parse_claims(text: str) -> list[dict[str, Any]] | None:
    """Extract the claims list from judge output. None if unparseable."""
    match = re.search(r"\{.*\}", text, re.DOTALL)
    if not match:
        return None
    try:
        parsed = json.loads(match.group(0))
    except json.JSONDecodeError:
        return None
    claims = parsed.get("claims")
    if not isinstance(claims, list):
        return None
    return [c for c in claims if isinstance(c, dict) and "claim" in c]


def _report(
    verdict: str, unsupported: list[str], claims_total: int, state: AgentState
) -> dict[str, Any]:
    return {
        "verdict": verdict,  # passed | revised | skipped
        "claims_total": claims_total,
        "claims_unsupported": len(unsupported),
        "unsupported_claims": unsupported,
        "attempts": state.get("verifier_attempts", 0),
    }


def _record_verifier(state: AgentState, t0: float, tin: int, tout: int) -> None:
    latency_ms = int((time.perf_counter() - t0) * 1000)
    state.setdefault("nodes_executed", []).append("verifier")
    state.setdefault("latency_ms_per_node", {})["verifier"] = latency_ms
    state["tokens_in"] = state.get("tokens_in", 0) + tin
    state["tokens_out"] = state.get("tokens_out", 0) + tout
