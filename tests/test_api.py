"""api 测试：三接口 + 统一错误结构；Fake LLM/Embedder/Retriever 注入，不连外部服务。"""

from __future__ import annotations

import json
import time
from pathlib import Path

import pytest
from fastapi.testclient import TestClient
from qdrant_client import QdrantClient

import api.main as api_main
from tests.fakes import FakeLLM, empty_retriever, fake_retriever


def _fake_embedder(texts: list[str]) -> list[list[float]]:
    return [[float(len(t) % 13), 0.1, 0.5] for t in texts]


def _read_bytes_with_retry(path: Path, attempts: int = 5) -> bytes:
    """本机安全代理会间歇性拦截文件读取，读失败时短暂重试。"""
    last: Exception | None = None
    for _ in range(attempts):
        try:
            return path.read_bytes()
        except OSError as exc:
            last = exc
            time.sleep(0.2)
    assert last is not None
    raise last


@pytest.fixture()
def client(tmp_path, monkeypatch):
    original_make_config = api_main.make_config

    def _cfg():
        cfg = original_make_config()
        cfg.sqlite_path = str(tmp_path / "api.db")
        cfg.qdrant_path = str(tmp_path / "qdrant")
        return cfg

    monkeypatch.setattr(api_main, "make_config", _cfg)
    monkeypatch.setattr(api_main, "make_upload_dir", lambda: tmp_path / "uploads")
    monkeypatch.setattr(api_main, "make_llm", lambda config: FakeLLM())
    monkeypatch.setattr(api_main, "make_embedder", lambda config: _fake_embedder)
    monkeypatch.setattr(api_main, "make_qdrant", lambda config: QdrantClient(":memory:"))
    monkeypatch.setattr(api_main, "make_retriever", lambda: fake_retriever)
    return TestClient(api_main.app)


def test_ingest_docx_returns_version_and_chunks(client, tmp_path):
    from scripts.gen_synthetic_data import generate

    path = generate(tmp_path / "src", count=1, seed=5)[0]
    content = _read_bytes_with_retry(path)

    resp = None
    for _ in range(10):
        resp = client.post(
            "/ingest",
            files={"file": (path.name, content, "application/octet-stream")},
            data={"tenant": "tenant_demo"},
        )
        if resp.status_code == 200:
            break
        time.sleep(0.5)

    assert resp is not None
    assert resp.status_code == 200, resp.text
    body = resp.json()
    assert body["chunks"] > 0
    assert body["index_version"].startswith("v")
    assert body["trace_id"]


def test_chat_streams_sse_events(client):
    resp = client.post("/chat", json={"question": "示例问题？", "session_id": "s1"})
    assert resp.status_code == 200
    body = resp.text
    assert "event: node" in body
    assert "event: answer" in body
    assert "依据 GB/T 19001-2016" in body
    assert "event: done" in body
    assert "trace_id" in body


def test_chat_falls_back_when_no_docs(client, monkeypatch):
    monkeypatch.setattr(api_main, "make_retriever", lambda: empty_retriever)
    resp = client.post("/chat", json={"question": "示例问题？"})
    assert resp.status_code == 200
    body = resp.text
    assert "event: error" not in body
    assert "event: done" in body


def test_eval_run_returns_report_and_gate(client, tmp_path):
    payload = {
        "cases": [
            {
                "case_id": "c1",
                "category": "基础",
                "question": "查询 GB/T 19001-2016 的要求？",
                "expected_sources": ["GB/T 19001-2016"],
            }
        ]
    }
    cases_path = tmp_path / "cases.json"
    cases_path.write_text(json.dumps(payload, ensure_ascii=False), encoding="utf-8")

    resp = client.post("/eval/run", json={"cases_path": str(cases_path)})
    assert resp.status_code == 200, resp.text
    body = resp.json()
    assert body["gate_passed"] is True
    assert Path(body["report_path"]).exists()
    assert "recall_at_k" in body["metrics"]
    assert body["trace_id"]


def test_ingest_rejects_unsupported_type(client):
    resp = client.post("/ingest", files={"file": ("a.txt", b"hello", "text/plain")})
    assert resp.status_code == 400
    err = resp.json()["error"]
    assert err["message"]
    assert err["trace_id"]


def test_eval_missing_cases_returns_unified_error(client):
    resp = client.post("/eval/run", json={"cases_path": "not_exists_anywhere.json"})
    assert resp.status_code == 422
    err = resp.json()["error"]
    assert "用例文件不存在" in err["message"]
    assert err["trace_id"]
