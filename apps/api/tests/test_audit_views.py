"""Run audit queries against fictional rows with an in-memory SQL adapter."""
from contextlib import contextmanager
import json
import sqlite3
from datetime import datetime, timedelta, timezone
from uuid import UUID

import pytest
from fastapi.testclient import TestClient

from regrag_api import server
from regrag_api.audit_auth import AUDIT_TOKEN_ENV


@contextmanager
def audit_fixture():
    db = sqlite3.connect(":memory:")
    db.create_function("jsonb_array_length", 1, lambda data: len(json.loads(data)))
    db.execute("""CREATE TABLE query_log (
        query_id, timestamp, user_id, raw_query, classification, sub_queries,
        retrieved_chunks, prompt_sent, model_id, raw_response, verified_response,
        citations_stripped, refusal_emitted, refusal_reason, latency_ms_total,
        latency_ms_by_stage, token_counts)""")
    for i in range(56):
        db.execute("INSERT INTO query_log VALUES (" + ",".join(["?"]*17) + ")", (
            str(UUID(int=i+1)),
            (datetime(2026,1,1,tzinfo=timezone.utc)+timedelta(minutes=i)).isoformat(),
            "eval-runner" if i else None, f"Fictional query {i}", "single_doc",
            "[]", '[{"chunk_id":"fixture","chunk_text":"Example passage"}]',
            "Test prompt","test","Test draft","Verified fixture",0,False,None,
            1250,'{"retrieve":1250}',"{}",
        ))

    class Cursor:
        def execute(self, sql, args):
            self.c = db.execute(sql.replace("%s", "?"), args)

        def fetchall(self):
            return self.c.fetchall()

        def fetchone(self):
            result = self.c.fetchone()
            if result is None:
                return None
            return [json.loads(v) if i in (5, 6, 15, 16) else v for i, v in enumerate(result)]

    class Connection:
        @contextmanager
        def cursor(self):
            yield Cursor()

    try:
        yield Connection()
    finally:
        db.close()


@pytest.fixture
def client(monkeypatch):
    monkeypatch.setenv(AUDIT_TOKEN_ENV, "fixture-only")
    monkeypatch.setattr(server, "_get_audit_conn", audit_fixture)
    return TestClient(server.app, headers={"Authorization":"Bearer fixture-only"})


def test_demo_filter_runs_before_limit(client):
    recent = client.get("/audit").json()
    assert len(recent) == 50
    assert all(r["user_id"] == "eval-runner" for r in recent)
    demo = client.get("/audit?demo_only=true").json()
    assert [r["raw_query"] for r in demo] == ["Fictional query 0"]
    assert demo[0]["n_chunks"] == 1


def test_eval_filter_and_empty_result(client):
    rows = client.get("/audit?user_id=eval-runner&limit=2").json()
    assert [r["raw_query"] for r in rows] == ["Fictional query 55", "Fictional query 54"]
    assert client.get("/audit?user_id=missing").json() == []
    assert client.get("/audit?demo_only=true&user_id=eval-runner").status_code == 400


def test_detail_matches_list(client):
    record = client.get("/audit?limit=1").json()[0]
    detail = client.get("/audit/" + record["query_id"]).json()
    assert detail["raw_query"] == record["raw_query"]
    assert detail["verified_response"] == "Verified fixture"
    assert detail["retrieved_chunks"][0]["chunk_text"] == "Example passage"
    assert detail["latency_ms_total"] == record["latency_ms_total"]
    assert client.get("/audit/" + str(UUID(int=100))).status_code == 404


def test_prompt_truncation_reports_the_unit_actually_measured():
    from regrag_api.audit.log import _build_row, MAX_PROMPT_CHARS

    short = "Test prompt"
    assert _build_row({"synthesize_prompt": short}, UUID(int=1))["prompt_sent"] == short
    long = "é" * (MAX_PROMPT_CHARS + 1)
    saved = _build_row({"synthesize_prompt": long}, UUID(int=1))["prompt_sent"]
    assert saved.startswith(long[:MAX_PROMPT_CHARS] + "\n\n")
    assert saved.endswith(f"original was {len(long)} characters]")
