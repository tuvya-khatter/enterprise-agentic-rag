"""Regression: the iteration cap must be enforced inside agent_node.

The original implementation set the fallback answer inside should_continue — a
conditional-edge function. LangGraph persists state changes only from nodes, so
the fallback was silently discarded and cap-hit queries returned an empty answer.
"""
from src.agents.nodes import MAX_ITERATIONS, agent_node, should_continue


class SearchHappyLLM:
    """Always wants to search again — the runaway-agent scenario."""

    def invoke_with_tools(self, system, messages, tools, max_tokens=2048, **kw):
        blocks = [{
            "type": "tool_use", "id": "tu_n", "name": "search_knowledge_base",
            "input": {"queries": ["more"], "reasoning": "need more"},
        }]
        return blocks, "tool_use", 100, 50, 0, 0


def make_state(iteration):
    return {
        "query": "q",
        "tenant_id": "acme",
        "messages": [{"role": "user", "content": "q"}],
        "iteration": iteration,
        "all_retrieved_chunks": [
            {"chunk_id": "c1", "document_id": "d1", "content": "text", "score": 0.5}
        ],
    }


def test_cap_hit_produces_fallback_answer_from_the_node():
    state = make_state(iteration=MAX_ITERATIONS - 1)  # this turn reaches the cap
    agent_node(state, SearchHappyLLM())
    assert state["is_done"] is True
    assert "unable to find sufficient information" in state["answer"]
    assert state["citations"]                      # built from accumulated chunks
    assert state["pending_tools"] == []            # the pending search is dropped


def test_below_cap_continues_searching():
    state = make_state(iteration=0)
    agent_node(state, SearchHappyLLM())
    assert state.get("is_done") is False
    assert state["pending_tools"][0]["name"] == "search_knowledge_base"
    assert should_continue(state) == "execute_tool"


def test_cap_hit_routes_to_end_not_verify():
    state = make_state(iteration=MAX_ITERATIONS - 1)
    agent_node(state, SearchHappyLLM())
    # cap-hit fallback answers skip the groundedness verifier (_finish_route)
    assert should_continue(state) == "end"
