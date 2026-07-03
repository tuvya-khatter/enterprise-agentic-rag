"""Groundedness verifier: audit verdicts, self-correction routing, fail-open."""
import json

from src.agents.nodes import _finish_route
from src.agents.verifier import verifier_node, verifier_route


class FakeLLM:
    """Stands in for BedrockLLM.invoke; returns queued responses in order."""

    def __init__(self, responses: list[str]):
        self.responses = list(responses)
        self.calls: list[tuple[str, str]] = []

    def invoke(self, system: str, user: str, **kwargs) -> tuple[str, int, int]:
        self.calls.append((system, user))
        return self.responses.pop(0), 100, 50


def make_state(**overrides) -> dict:
    state = {
        "query": "What is S3?",
        "tenant_id": "acme",
        "messages": [
            {"role": "user", "content": "What is S3?"},
            {"role": "assistant", "content": [
                {"type": "tool_use", "id": "tu_answer", "name": "answer_directly",
                 "input": {"answer": "...", "reasoning": "..."}},
            ]},
        ],
        "answer": "S3 is object storage [1]. It was launched in 1996 [1].",
        "citations": [
            {"id": "1", "chunk_id": "c1", "document_id": "d1",
             "content": "Amazon S3 is an object storage service.", "score": 0.9}
        ],
        # Full-text chunks the verifier audits against (citations are truncated)
        "all_retrieved_chunks": [
            {"id": "1", "chunk_id": "c1", "document_id": "d1",
             "content": "Amazon S3 is an object storage service.", "score": 0.9}
        ],
        "is_done": True,
        "iteration": 2,
    }
    state.update(overrides)
    return state


def judge(claims: list[tuple[str, bool]]) -> str:
    return json.dumps({"claims": [{"claim": c, "supported": s} for c, s in claims]})


# ── Verdicts ──────────────────────────────────────────────────────────────────

def test_all_claims_supported_passes():
    state = make_state()
    llm = FakeLLM([judge([("S3 is object storage", True)])])
    verifier_node(state, llm)
    assert state["groundedness"]["verdict"] == "passed"
    assert state["groundedness"]["claims_unsupported"] == 0
    assert verifier_route(state) == "end"


def test_unsupported_claim_triggers_self_correction():
    state = make_state()
    llm = FakeLLM([judge([("S3 is object storage", True), ("launched in 1996", False)])])
    verifier_node(state, llm)
    # No verdict yet — the agent gets one chance to re-search or revise
    assert "groundedness" not in state
    assert state["verifier_attempts"] == 1
    assert state["is_done"] is False
    feedback = state["messages"][-1]["content"]
    # Protocol: the answer_directly tool_use must be answered before the text
    assert feedback[0]["type"] == "tool_result"
    assert feedback[0]["tool_use_id"] == "tu_answer"
    assert "launched in 1996" in feedback[-1]["text"]
    assert verifier_route(state) == "revise"


def test_second_failure_strips_claims_and_revises():
    state = make_state(verifier_attempts=1)
    llm = FakeLLM([
        judge([("S3 is object storage", True), ("launched in 1996", False)]),
        "S3 is object storage [1].",  # the rewrite call
    ])
    verifier_node(state, llm)
    assert state["groundedness"]["verdict"] == "revised"
    assert state["groundedness"]["unsupported_claims"] == ["launched in 1996"]
    assert state["answer"] == "S3 is object storage [1]."
    assert verifier_route(state) == "end"


# ── Fail-open behaviour ───────────────────────────────────────────────────────

def test_malformed_judge_output_fails_open():
    state = make_state()
    llm = FakeLLM(["I think the answer looks fine!"])  # no JSON at all
    verifier_node(state, llm)
    assert state["groundedness"]["verdict"] == "skipped"
    assert verifier_route(state) == "end"


def test_judge_exception_fails_open():
    class ExplodingLLM:
        def invoke(self, *a, **kw):
            raise RuntimeError("bedrock down")

    state = make_state()
    verifier_node(state, ExplodingLLM())
    assert state["groundedness"]["verdict"] == "skipped"


def test_verifier_records_telemetry():
    state = make_state()
    llm = FakeLLM([judge([("S3 is object storage", True)])])
    verifier_node(state, llm)
    assert "verifier" in state["nodes_executed"]
    assert "verifier" in state["latency_ms_per_node"]
    assert state["tokens_in"] == 100
    assert state["tokens_out"] == 50


# ── Routing into the verifier (_finish_route) ─────────────────────────────────

def test_cited_answer_routes_to_verifier():
    assert _finish_route(make_state()) == "verify"


def test_clarification_skips_verifier():
    assert _finish_route(make_state(clarification_needed="Which region?")) == "end"


def test_uncited_answer_skips_verifier():
    assert _finish_route(make_state(citations=[])) == "end"


def test_existing_verdict_skips_verifier():
    state = make_state(groundedness={"verdict": "passed"})
    assert _finish_route(state) == "end"


def test_iteration_cap_skips_verifier():
    assert _finish_route(make_state(iteration=5)) == "end"
