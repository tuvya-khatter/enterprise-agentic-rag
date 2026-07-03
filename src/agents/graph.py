"""LangGraph wiring for the ReAct agentic loop with groundedness verification.

Graph structure
───────────────
  agent  ──[should_continue]──► tool_executor ──► agent  (loop)
    │
    ├──[= "verify"]──► verifier ──[verifier_route = "revise"]──► agent
    │                     │            (self-correction: unsupported claims
    │                     │             sent back for re-search / revision)
    │                     └──[= "end"]──► END
    │
    └──[= "end"]──► END   (clarifications, uncited answers, cap hits)

The agent node calls Claude with tool schemas. Claude decides what to do next.
tool_executor runs the chosen tool and appends the result to the message history.
Every cited answer passes through the verifier before leaving the system: each
claim is audited against the chunks it cites, and ungrounded claims trigger one
self-correction pass before being stripped.

Old fixed pipeline (removed):
  planner → retriever → synthesizer → critic → [retry or end]
"""
from functools import partial

from langgraph.graph import END, StateGraph
from sqlalchemy.orm import Session

from src.agents.llm import BedrockLLM
from src.agents.nodes import agent_node, should_continue, tool_executor_node
from src.agents.state import AgentState
from src.agents.tools import ToolExecutor
from src.agents.verifier import verifier_node, verifier_route
from src.retrieval.embeddings import BedrockEmbeddings
from src.retrieval.hybrid import HybridRetriever
from src.retrieval.rerank import Reranker


def build_agent(db: Session):
    """Build a compiled LangGraph ReAct agent with per-request dependencies."""
    llm = BedrockLLM()
    embedder = BedrockEmbeddings()
    retriever = HybridRetriever(db, embedder)
    reranker = Reranker()
    executor = ToolExecutor(retriever, reranker)

    graph = StateGraph(AgentState)

    graph.add_node("agent", partial(agent_node, llm=llm))
    graph.add_node("tool_executor", partial(tool_executor_node, executor=executor))
    graph.add_node("verifier", partial(verifier_node, llm=llm))

    graph.set_entry_point("agent")

    # After each agent turn: run the chosen tool, audit the answer, or finish
    graph.add_conditional_edges(
        "agent",
        should_continue,
        {
            "execute_tool": "tool_executor",
            "verify": "verifier",
            "end": END,
        },
    )

    # After executing a tool: always return to the agent for the next decision
    graph.add_edge("tool_executor", "agent")

    # After verification: ship the audited answer, or send the agent back
    # to self-correct the claims that failed the audit
    graph.add_conditional_edges(
        "verifier",
        verifier_route,
        {
            "revise": "agent",
            "end": END,
        },
    )

    return graph.compile()
