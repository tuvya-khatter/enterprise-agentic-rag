"""Demo web-console routes: dev-gated token minting + static page serving."""
from unittest.mock import MagicMock

import pytest
from fastapi.testclient import TestClient

import src.api.main as api_main
from src.auth.jwt import decode_token
from src.storage.db import get_db


@pytest.fixture()
def fake_db():
    return MagicMock()


@pytest.fixture()
def client(fake_db):
    api_main.app.dependency_overrides[get_db] = lambda: fake_db
    with TestClient(api_main.app) as test_client:
        yield test_client
    api_main.app.dependency_overrides.clear()


def test_demo_token_issues_valid_jwt_in_development(client, monkeypatch):
    monkeypatch.setattr(api_main.settings, "app_env", "development")
    resp = client.get("/v1/demo-token?tenant=default")
    assert resp.status_code == 200
    body = resp.json()
    assert body["tenant"] == "default"
    payload = decode_token(body["token"])          # raises if the token is invalid
    assert payload["tenant_id"] == "default"


def test_demo_token_hidden_outside_development(client, monkeypatch):
    monkeypatch.setattr(api_main.settings, "app_env", "production")
    resp = client.get("/v1/demo-token?tenant=default")
    assert resp.status_code == 404


def test_demo_token_rejects_bad_tenant(client, monkeypatch):
    monkeypatch.setattr(api_main.settings, "app_env", "development")
    resp = client.get("/v1/demo-token?tenant=UPPER CASE!")
    assert resp.status_code == 422


def test_index_serves_html(client):
    resp = client.get("/")
    assert resp.status_code == 200
    assert resp.headers["content-type"].startswith("text/html")
    assert "ENTERPRISE" in resp.text
