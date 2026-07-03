"""Regression: parallel tool calls — every tool_use id must get a tool_result.

Claude may emit several tool_use blocks in a single assistant turn. The original
implementation answered only the first, and Bedrock rejected the next request:
"tool_use ids were found without tool_result blocks immediately after".
"""
import json

from src.agents.nodes import tool_executor_node


class FakeExecutor:
    def __init__(self):
        self.calls = []

    def execute(self, tool_name, tool_input, tenant_id):
        self.calls.append((tool_name, tool_input, tenant_id))
        return {
            "chunks": [
                {"chunk_id": f"c-{len(self.calls)}", "document_id": "d1",
                 "content": "...", "score": 0.9, "id": "1"}
            ],
            "total_found": 1,
        }


def make_state(pending):
    return {
        "query": "q",
        "tenant_id": "acme",
        "messages": [{"role": "user", "content": "q"}],
        "pending_tools": pending,
    }


def test_every_parallel_tool_call_gets_a_tool_result():
    state = make_state([
        {"name": "search_knowledge_base", "input": {"queries": ["a"]}, "id": "tu_1"},
        {"name": "search_knowledge_base", "input": {"queries": ["b"]}, "id": "tu_2"},
    ])
    executor = FakeExecutor()
    tool_executor_node(state, executor)

    assert len(executor.calls) == 2
    results = state["messages"][-1]["content"]
    assert [r["type"] for r in results] == ["tool_result", "tool_result"]
    assert {r["tool_use_id"] for r in results} == {"tu_1", "tu_2"}
    assert state["pending_tools"] == []


def test_results_land_in_one_user_message():
    state = make_state([
        {"name": "search_knowledge_base", "input": {"queries": ["a"]}, "id": "tu_1"},
        {"name": "search_knowledge_base", "input": {"queries": ["b"]}, "id": "tu_2"},
    ])
    tool_executor_node(state, FakeExecutor())
    # exactly one message appended, role user (Anthropic convention)
    assert len(state["messages"]) == 2
    assert state["messages"][-1]["role"] == "user"


def test_chunks_deduplicate_across_parallel_searches():
    class DupExecutor(FakeExecutor):
        def execute(self, tool_name, tool_input, tenant_id):
            self.calls.append(tool_name)
            return {
                "chunks": [{"chunk_id": "same-chunk", "document_id": "d1",
                            "content": "...", "score": 0.9, "id": "1"}],
                "total_found": 1,
            }

    state = make_state([
        {"name": "search_knowledge_base", "input": {"queries": ["a"]}, "id": "tu_1"},
        {"name": "search_knowledge_base", "input": {"queries": ["b"]}, "id": "tu_2"},
    ])
    tool_executor_node(state, DupExecutor())
    assert len(state["all_retrieved_chunks"]) == 1


def test_tool_result_content_is_json():
    state = make_state([
        {"name": "search_knowledge_base", "input": {"queries": ["a"]}, "id": "tu_1"},
    ])
    tool_executor_node(state, FakeExecutor())
    payload = json.loads(state["messages"][-1]["content"][0]["content"])
    assert payload["total_found"] == 1
