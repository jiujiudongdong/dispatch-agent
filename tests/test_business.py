"""Exercise the support benchmark without a network connection or large models."""

import hashlib
import json
import os

import pytest

from scripts import check_business as ops


def test_isolated_offline_search_does_not_touch_the_configured_index(tmp_path, monkeypatch):
    from agentkit.data_platform import local_search

    monkeypatch.setenv("QDRANT_PATH", str(tmp_path / "live-index"))
    monkeypatch.setenv("SQLITE_PATH", str(tmp_path / "live.db"))
    monkeypatch.setenv("VOCABULARY_PROFILE", "invalid")
    monkeypatch.setattr(local_search, "embed", lambda texts: [[1.0, 0.0] for _ in texts])
    monkeypatch.setattr(local_search, "rerank", lambda q, texts: [4.0] * len(texts))
    source = "文档索引完成后可以查询。".encode()
    (tmp_path / "guide.md").write_bytes(source)
    meta = {"path": "guide.md", "sha256": hashlib.sha256(source).hexdigest()}
    monkeypatch.setitem(ops.SOURCES, "files", {"guide": meta})
    monkeypatch.setattr(ops, "PACK", tmp_path)
    target = {"source": "guide", "contains": ["文档索引"]}
    case = {"id": "one", "question": "文档索引何时可以查询？", "expected": [target]}
    (tmp_path / "cases.json").write_text(json.dumps([case]), encoding="utf8")
    report = ops.evaluate(tmp_path, offline=True)
    assert report["metrics"]["hits_at_5"] == 1
    assert "文档索引" not in json.dumps(report, ensure_ascii=False)
    assert os.environ["VOCABULARY_PROFILE"] == "invalid"
    assert not (tmp_path / "live.db").exists() and not (tmp_path / "live-index").exists()


def test_pinned_download_and_offline_guard(tmp_path, monkeypatch):
    body = "文档来源".encode()
    meta = {"path": "fixture.md", "sha256": hashlib.sha256(body).hexdigest()}
    monkeypatch.setitem(ops.SOURCES["files"], "fixture", meta)
    with pytest.raises(FileNotFoundError):
        ops.load_source(tmp_path, "fixture", True)
    cached = tmp_path / "fixture.md"
    cached.write_bytes(body)
    assert ops.load_source(tmp_path, "fixture", True) == "文档来源"
    cached.write_bytes(body + b".")
    with pytest.raises(ValueError, match="digest"):
        ops.load_source(tmp_path, "fixture", False)


def test_extract_prose_ignores_embedded_comments_examples_and_links():
    source = """---
title: 文档测试
---
<!-- 旧版说明 -->
## 公开说明 {#intro}
```yaml
不读取命令
```
[说明](https://example.org)必须检查。
{{< note >}}
不可执行示例。
"""
    assert list(ops.sections(source)) == [
        (True, "公开说明"),
        (False, "说明必须检查。"),
        (False, "不可执行示例。"),
    ]


def test_match_requires_both_source_and_conjunctive_evidence():
    expected = {"source": "guide", "contains": ["ConfigMap", "变更"]}
    assert ops.match({"file": "guide.docx", "text": "configmap变 更"}, expected)
    assert not ops.match({"file": "guide.docx", "text": "configmap"}, expected)
    assert not ops.match({"file": "other.docx", "text": "configmap变更"}, expected)


def test_final_event_is_required_and_literal_data_in_evidence_is_preserved():
    payload = {"route": "search", "evidence": [{"text": "parameters\u2028data: value"}]}
    encoded = json.dumps(payload, ensure_ascii=False)
    partial = 'event: answer\r\ndata: {"delta": "candidate"}\r\n\r\n'
    with pytest.raises(RuntimeError, match="final search"):
        ops.search_result(partial)
    assert ops.search_result(partial + "event: done\r\ndata: " + encoded + "\r\n\r\n") == payload


def test_negative_rejection_requires_no_match_and_no_evidence():
    negative = {"id": "x", "expected": []}
    empty = {"route": "search", "evidence": []}
    nonempty = {"route": "no_match", "evidence": [{"chunk": "a"}]}
    rows = [ops.score(negative, result, 2) for result in (empty, nonempty)]
    assert ops.summary(rows)["negative_rejected"] == 0


def test_hits_keep_top_five_and_subquestion_alignment_separate():
    case = {"id": "x", "expected": [{"source": f"doc{n}", "contains": ["术语"]} for n in (1, 2)]}
    hits = [
        {"file": f"doc{n}.docx", "chunk": str(k), "text": "术语", "parts": [3 - n]}
        for k, n in enumerate([1, 1, 1, 1, 1, 2])
    ]
    result = {"route": "search", "evidence": hits}
    row = ops.score(case, result, 20)
    assert row["hit_ranks"] == [1, None] and row["assigned_ranks"] == [None, None]
    hits.reverse()
    complete = ops.score(case, result, 10)
    negative = ops.score({"id": "z", "expected": []}, {"route": "no_match", "evidence": []}, 3)
    metrics = ops.summary([row, complete, negative])
    assert metrics["cross_hits_at_5"] == 3 and metrics["cross_complete"] == 1
    assert metrics["cross_assigned_complete"] == 0
    assert metrics["negative_rejected"] == 1 and metrics["median_search_ms"] == 10


def test_manifest_and_question_definitions():
    data = json.loads((ops.PACK / "cases.json").read_text(encoding="utf8"))
    assert len({c["id"] for c in data}) == len(data)
    assert {len(c["expected"]) for c in data} == {0, 1, 2}
    assert {t["source"] for c in data for t in c["expected"]} == set(ops.SOURCES["files"])
    assert all(len(row["sha256"]) == 64 for row in ops.SOURCES["files"].values())
    assert all(t["contains"] and all(t["contains"]) for c in data for t in c["expected"])


def test_local_pack_uses_no_external_corpus_or_answer_service(tmp_path, monkeypatch, capsys):
    from agentkit.data_platform import local_search
    from api import main
    from scripts import check_local_business as local

    monkeypatch.setattr(ops, "load_source", lambda *a: pytest.fail("external source requested"))
    monkeypatch.setattr(main, "make_llm", lambda *a: pytest.fail("unexpected generation"))
    monkeypatch.setattr(local_search, "embed", lambda texts: [[1.0, 0.0]] * len(texts))
    monkeypatch.setattr(local_search, "rerank", lambda q, texts: [2.0] * len(texts))
    docs = tmp_path / "documents"
    docs.mkdir()
    (docs / "example-private.docx").write_bytes(ops.office("冷备切换需先保存日志。"))
    case = {
        "id": "sensitive-id",
        "question": "冷备切换前怎么做",
        "expected": [{"source": "example-private", "contains": ["保存日志"]}],
    }
    labels = tmp_path / "cases.json"
    labels.write_text(json.dumps([case]), encoding="utf8")
    report = local.evaluate(tmp_path)
    assert report["metrics"]["hits_at_5"] == 1 and report["cases"][0]["id"] == 1
    exported = json.dumps(report, ensure_ascii=False) + capsys.readouterr().out
    assert not any(t in exported for t in ["example-private", "sensitive-id", "冷备", "日志"])
    case["expected"][0]["contains"] = ["   "]
    labels.write_text(json.dumps([case]), encoding="utf8")
    with pytest.raises(ValueError, match="row 1"):
        local.load_pack(tmp_path)
    (docs / "example-private.pdf").write_bytes(b"dummy")
    with pytest.raises(ValueError, match="distinct"):
        local.load_pack(tmp_path)
