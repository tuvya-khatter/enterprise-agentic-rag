"""API integration tests: JWT auth → agent → response contract, with Bedrock/DB mocked.

These run in CI with no AWS credentials and no Postgres: the agent graph is
replaced with a canned final_state and the DB session with a stub. What they
verify is the real FastAPI wiring — auth, response schema, groundedness block,
metrics endpoint, and query logging.
"""
from unittest.mock import MagicMock

import pytest
from fastapi.testclient import TestClient

import src.api.main as api_main
from src.auth.jwt import create_access_token
from src.storage.db import get_db


@pytest.fixture()
def fake_db():
    return MagicMock()


@pytest.fixture()
def client(fake_db, monkeypatch):
    final_state = {
        "answer": "S3 is Amazon's object storage service [1].",
        "citations": [
            {"id": "1", "chunk_id": "c1", "document_id": "d1",
             "content": "Amazon S3 is an object storage service.", "score": 0.91}
        ],
        "groundedness": {
            "verdict": "passed",
            "claims_total": 1,
            "claims_unsupported": 0,
            "unsupported_claims": [],
            "attempts": 0,
        },
        "messages": [
            {"role": "user", "content": "What is S3?"},
            {"role": "assistant", "content": [
                {"type": "tool_use", "id": "t1", "name": "search_knowledge_base",
                 "input": {"queries": ["what is S3"], "reasoning": "need context"}},
            ]},
            {"role": "assistant", "content": [
                {"type": "tool_use", "id": "t2", "name": "answer_directly",
                 "input": {"answer": "...", "reasoning": "grounded"}},
            ]},
        ],
        "nodes_executed": ["agent", "tool:search_knowledge_base", "agent", "verifier"],
        "iteration": 2,
        "latency_ms_per_node": {"agent": 340, "tool:search_knowledge_base": 125, "verifier": 210},
        "tokens_in": 150,
        "tokens_out": 312,
        "cache_write_tokens": 820,
        "cache_read_tokens": 0,
    }
    fake_agent = MagicMock()
    fake_agent.invoke.return_value = final_state
    monkeypatch.setattr(api_main, "build_agent", lambda db: fake_agent)

    api_main.app.dependency_overrides[get_db] = lambda: fake_db
    with TestClient(api_main.app) as test_client:
        yield test_client
    api_main.app.dependency_overrides.clear()


@pytest.fixture()
def auth_header():
    token = create_access_token(user_id="user-1", tenant_id="acme-corp")
    return {"Authorization": f"Bearer {token}"}


# ── /v1/query ─────────────────────────────────────────────────────────────────

def test_query_returns_full_response_contract(client, auth_header):
    resp = client.post("/v1/query", json={"query": "What is S3?"}, headers=auth_header)
    assert resp.status_code == 200
    body = resp.json()

    assert body["answer"].startswith("S3 is")
    assert body["citations"][0]["chunk_id"] == "c1"
    assert body["agent_trace"]["total_searches"] == 1
    assert body["agent_trace"]["iterations"] == 2
    assert "verifier" in body["agent_trace"]["nodes_executed"]
    assert body["metadata"]["cache_write_tokens"] == 820
    assert body["metadata"]["request_id"].startswith("req_")
    assert body["metadata"]["cost_usd"] > 0


def test_query_surfaces_groundedness_verdict(client, auth_header):
    body = client.post("/v1/query", json={"query": "What is S3?"}, headers=auth_header).json()
    assert body["groundedness"]["verdict"] == "passed"
    assert body["groundedness"]["claims_total"] == 1
    assert body["groundedness"]["claims_unsupported"] == 0


def test_query_writes_audit_log(client, auth_header, fake_db):
    client.post("/v1/query", json={"query": "What is S3?"}, headers=auth_header)
    fake_db.add.assert_called_once()
    log_row = fake_db.add.call_args[0][0]
    assert log_row.tenant_id == "acme-corp"
    assert log_row.critic_passed is True
    fake_db.commit.assert_called_once()


# ── Auth ──────────────────────────────────────────────────────────────────────

def test_query_without_token_is_rejected(client):
    resp = client.post("/v1/query", json={"query": "What is S3?"})
    assert resp.status_code == 401  # HTTPBearer: no credentials supplied


def test_query_with_garbage_token_is_rejected(client):
    resp = client.post(
        "/v1/query",
        json={"query": "What is S3?"},
        headers={"Authorization": "Bearer not-a-jwt"},
    )
    assert resp.status_code == 401


def test_query_validates_request_body(client, auth_header):
    resp = client.post("/v1/query", json={"query": ""}, headers=auth_header)
    assert resp.status_code == 422  # min_length=1


# ── Observability endpoints ───────────────────────────────────────────────────

def test_metrics_endpoint_exposes_rag_metrics(client, auth_header):
    client.post("/v1/query", json={"query": "What is S3?"}, headers=auth_header)
    resp = client.get("/metrics")
    assert resp.status_code == 200
    assert "rag_queries_total" in resp.text
    assert "rag_groundedness_total" in resp.text


def test_health_reports_component_status(client, fake_db):
    resp = client.get("/health")
    assert resp.status_code == 200
    body = resp.json()
    assert body["status"] in ("healthy", "degraded")
    assert body["postgres"] == "up"  # fake session executes without error
