"""LangGraph node implementations for the ReAct agentic loop.

Architecture
────────────
  agent_node  →  [conditional]  →  tool_executor_node  →  agent_node  → ...
                      ↓ done
                     END

The agent_node calls Claude with the full message history and a tool schema.
Claude decides which tool to call next (or terminates with answer_directly).
tool_executor_node runs the chosen tool and appends the result to messages.
The loop continues until Claude calls answer_directly or request_clarification,
or until MAX_ITERATIONS is reached.

This replaces the old fixed pipeline:
  planner → retriever → synthesizer → critic → [retry or end]
"""
import json
import time
from typing import Any

import structlog

from src.agents.llm import BedrockLLM
from src.agents.state import AgentState
from src.agents.tools import TOOL_DEFINITIONS, ToolExecutor

logger = structlog.get_logger()

# Hard cap on agent turns (each turn = one Claude call + one tool execution).
# Prevents runaway loops. Increase if you add more tools / expect deeper reasoning.
MAX_ITERATIONS = 5

AGENT_SYSTEM = """You are an enterprise knowledge assistant with access to a private document knowledge base.

Your goal: answer the user's question accurately, completely, and with citations to source documents.

## Available tools

- **search_knowledge_base** — hybrid retrieval (vector + keyword) over the tenant's document corpus.
  Call this before answering. You may call it multiple times with different queries
  to build up context for complex, multi-part questions.

- **answer_directly** — emit your final answer. Every factual claim MUST cite the chunk
  it came from using inline [1], [2], [3] notation. If the chunks don't support a claim,
  do NOT make it — say "I don't have enough information."

- **request_clarification** — ask the user for more information. Use ONLY when the query
  is genuinely ambiguous in a way that changes what you would search for.
  Do not use this to avoid searching.

## Rules

1. Always call search_knowledge_base at least once before calling answer_directly.
2. For multi-part questions, call search_knowledge_base multiple times with targeted queries —
   one for each distinct sub-topic — then synthesize across all results.
3. When you have enough context, call answer_directly with grounded, cited answer.
4. Never fabricate information. If the knowledge base doesn't contain the answer, say so.
5. Use ONLY information from the retrieved chunks. Do NOT add facts from your general
   knowledge, even when you are certain they are true — an unretrieved fact is an
   ungrounded fact, and your answer will be audited claim-by-claim against the chunks.
   A short, fully-grounded answer beats a comprehensive one padded with unretrieved facts.
"""


# ── Agent node ────────────────────────────────────────────────────────────────

def agent_node(state: AgentState, llm: BedrockLLM) -> AgentState:
    """One turn of the ReAct loop.

    Sends the current message history to Claude with the tool schema.
    Claude responds with either:
      - A tool_use block  → we set pending_tool_* and route to tool_executor
      - answer_directly   → we extract the answer, mark is_done=True, route to END
      - request_clarification → mark is_done=True, route to END
    """
    t0 = time.perf_counter()

    # Initialise message history on the very first turn
    if not state.get("messages"):
        state["messages"] = [{"role": "user", "content": state["query"]}]

    content_blocks, stop_reason, tin, tout, cache_write, cache_read = llm.invoke_with_tools(
        system=AGENT_SYSTEM,
        messages=state["messages"],
        tools=TOOL_DEFINITIONS,
        # Cited answers + forced reasoning fields get long; too small a cap
        # truncates the tool-call JSON mid-stream and drops required keys.
        max_tokens=2048,
    )

    # Append Claude's response to the conversation so the next turn has full context
    state["messages"].append({"role": "assistant", "content": content_blocks})

    # Claude may emit SEVERAL tool_use blocks in one turn (parallel tool calls) —
    # every one of them must eventually get a tool_result, or the next API call
    # is rejected with a ValidationException.
    tool_blocks = [
        b for b in content_blocks if isinstance(b, dict) and b.get("type") == "tool_use"
    ]
    terminal = next(
        (b for b in tool_blocks if b["name"] in ("answer_directly", "request_clarification")),
        None,
    )

    if not tool_blocks:
        # Claude returned plain text without a tool call — treat as a final answer
        text = next(
            (b["text"] for b in content_blocks if isinstance(b, dict) and b.get("type") == "text"),
            "",
        )
        logger.warning("agent_no_tool_call", stop_reason=stop_reason)
        state["answer"] = text or "I was unable to generate a response."
        state["citations"] = _build_citations(state.get("all_retrieved_chunks", []))
        state["is_done"] = True

    elif terminal is not None and terminal["name"] == "answer_directly":
        # Terminal tool: extract the answer and finish. If the loop resumes
        # (verifier retry), the verifier synthesizes tool_results for this turn.
        # Model-generated input is untrusted: the "answer" key can be missing when
        # the response was truncated at max_tokens — fail soft, never KeyError.
        answer = terminal["input"].get("answer", "")
        if not answer:
            logger.warning("agent_answer_missing", stop_reason=stop_reason)
            answer = (
                "I was unable to produce a complete answer. Please retry or "
                "rephrase the question."
            )
        state["answer"] = answer
        state["citations"] = _build_citations(state.get("all_retrieved_chunks", []))
        state["is_done"] = True
        logger.info("agent_answered", iteration=state.get("iteration", 0))

    elif terminal is not None:
        # request_clarification — relay the question to the caller
        question = terminal["input"].get("question", "Could you rephrase your question?")
        state["clarification_needed"] = question
        state["answer"] = f"Clarification needed: {question}"
        state["citations"] = []
        state["is_done"] = True
        logger.info("agent_clarification_requested")

    else:
        # Non-terminal tools (e.g. search_knowledge_base): hand ALL of them to
        # tool_executor so each tool_use id gets a matching tool_result
        state["pending_tools"] = [
            {"name": b["name"], "input": b["input"], "id": b["id"]} for b in tool_blocks
        ]
        state["is_done"] = False
        logger.info(
            "agent_tools_selected",
            tools=[b["name"] for b in tool_blocks],
            iteration=state.get("iteration", 0),
        )

    state["iteration"] = state.get("iteration", 0) + 1

    # Hard safety cap — enforced HERE in the node, not in should_continue:
    # LangGraph persists state changes only from nodes; mutations made inside a
    # conditional-edge function are silently discarded.
    if not state.get("is_done") and state["iteration"] >= MAX_ITERATIONS:
        logger.warning("agent_iteration_cap_hit", iteration=state["iteration"])
        state["pending_tools"] = []
        if not state.get("answer"):
            state["answer"] = (
                "I was unable to find sufficient information to answer your question "
                "within the allowed number of search steps."
            )
            state["citations"] = _build_citations(state.get("all_retrieved_chunks", []))
        state["is_done"] = True

    _record(state, "agent", t0, tin, tout, cache_write, cache_read)
    return state


# ── Tool executor node ────────────────────────────────────────────────────────

def tool_executor_node(state: AgentState, executor: ToolExecutor) -> AgentState:
    """Run every tool Claude chose this turn and append the results.

    All results go back in ONE user-role message with one tool_result block per
    tool_use id (Anthropic API convention — every id must be answered).
    """
    t0 = time.perf_counter()

    result_blocks = []
    tool_names = []
    for tool in state["pending_tools"]:
        result = executor.execute(tool["name"], tool["input"], state["tenant_id"])
        tool_names.append(tool["name"])

        # Accumulate retrieved chunks for citation building later.
        # Deduplicate across multiple search calls.
        if tool["name"] == "search_knowledge_base" and result.get("chunks"):
            existing = state.get("all_retrieved_chunks", [])
            seen_ids = {c["chunk_id"] for c in existing}
            for chunk in result["chunks"]:
                if chunk["chunk_id"] not in seen_ids:
                    existing.append(chunk)
                    seen_ids.add(chunk["chunk_id"])
            state["all_retrieved_chunks"] = existing

        result_blocks.append(
            {
                "type": "tool_result",
                "tool_use_id": tool["id"],
                "content": json.dumps(result),
            }
        )
        logger.info(
            "tool_executed",
            tool=tool["name"],
            chunks_found=result.get("total_found", "n/a"),
        )

    state["messages"].append({"role": "user", "content": result_blocks})
    state["pending_tools"] = []

    _record(state, f"tool:{'+'.join(tool_names)}", t0, 0, 0)
    return state


# ── Conditional edge ──────────────────────────────────────────────────────────

def should_continue(state: AgentState) -> str:
    """Route after agent_node. Pure function — LangGraph discards edge mutations.

    Returns "verify" when a cited answer is ready for the groundedness check,
    "end" when the loop is finished, or "execute_tool" when non-terminal
    tools are pending. The iteration cap is enforced inside agent_node.
    """
    if state.get("is_done", False):
        return _finish_route(state)
    return "execute_tool"


def _finish_route(state: AgentState) -> str:
    """Decide whether a finished answer still needs the groundedness check."""
    if state.get("clarification_needed"):
        return "end"       # nothing factual to verify
    if not state.get("citations"):
        return "end"       # no cited chunks to audit against
    if state.get("groundedness"):
        return "end"       # verifier already delivered its verdict
    if state.get("iteration", 0) >= MAX_ITERATIONS:
        return "end"       # cap-hit fallback answers are not worth a retry loop
    return "verify"


# ── Helpers ───────────────────────────────────────────────────────────────────

def _build_citations(chunks: list[dict[str, Any]]) -> list[dict[str, Any]]:
    """Convert accumulated retrieved chunks into the citation format for the API response."""
    return [
        {
            "id": str(i + 1),
            "chunk_id": c["chunk_id"],
            "document_id": c["document_id"],
            "content": c["content"][:200] + ("..." if len(c["content"]) > 200 else ""),
            "score": c["score"],
        }
        for i, c in enumerate(chunks[:10])  # cap at 10 citations in the response
    ]


def _record(
    state: AgentState,
    node: str,
    t0: float,
    tin: int,
    tout: int,
    cache_write: int = 0,
    cache_read: int = 0,
) -> None:
    latency_ms = int((time.perf_counter() - t0) * 1000)
    state.setdefault("nodes_executed", []).append(node)
    state.setdefault("latency_ms_per_node", {})[node] = latency_ms
    state["tokens_in"]          = state.get("tokens_in", 0)          + tin
    state["tokens_out"]         = state.get("tokens_out", 0)         + tout
    state["cache_write_tokens"] = state.get("cache_write_tokens", 0) + cache_write
    state["cache_read_tokens"]  = state.get("cache_read_tokens", 0)  + cache_read
