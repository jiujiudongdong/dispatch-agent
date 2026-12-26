"""Exercise the real snapshot, ranking, graph, and SSE paths using deterministic model doubles."""

import json
from io import BytesIO

import pytest
from docx import Document
from fastapi.testclient import TestClient

from agentkit.data_platform import local_search
from agentkit.data_platform.version import active_version
from api import main
from app.nodes.common import evidence_for
from tests.fakes import FakeLLM


def document(name, text):
    buf = BytesIO()
    doc = Document()
    for line in text.splitlines():
        doc.add_paragraph(line)
    doc.save(buf)
    return "files", (name, buf.getvalue())


def batch():
    return [
        document("storage.docx", "XR10001 录像需要手动下载。"),
        document("camera.docx", "XR20002 相机需要授权。"),
    ]


@pytest.fixture
def client(tmp_path, monkeypatch):
    monkeypatch.setenv("LOCAL_RETRIEVAL", "true")
    monkeypatch.setenv("SQLITE_PATH", str(tmp_path / "db.sqlite"))
    monkeypatch.setenv("QDRANT_PATH", str(tmp_path / "vec"))
    monkeypatch.setattr(local_search, "embed", lambda texts: [[1.0, 0.0] for _ in texts])
    monkeypatch.setattr(local_search, "rerank", lambda q, ts: [-1.0] * len(ts))
    return TestClient(main.app)


def query(client, question, mode="search"):
    response = client.post("/chat", json={"question": question, "mode": mode})
    assert response.status_code == 200
    return json.loads(response.text.strip().split("data: ")[-1])


QUESTION = "XR10001 如何保存？另外，XR20002 怎么授权？"


def test_multi_file_and_unknown_reference(client, monkeypatch):
    monkeypatch.setattr(main, "make_llm", lambda _: pytest.fail("unexpected chat model"))
    result = client.post("/ingest/batch", files=batch()).json()
    assert result["documents"] == 2
    done = query(client, QUESTION)
    assert done["route"] == "search"
    assert len(done["parts"]) == 2
    assert [e["file"] for e in done["evidence"]] == ["storage.docx", "camera.docx"]
    assert all(e["version"] == result["index_version"] for e in done["evidence"])
    assert done["retrieval_steps"][-1]["missing"] == 0
    missing = query(client, QUESTION.replace("XR20002", "XR99999"))
    assert missing["missing"] == [2]
    assert missing["route"] == "no_match" and not missing["evidence"]


def test_validation_does_not_replace_active_version(client):
    before = client.post("/ingest/batch", files=batch()).json()["index_version"]
    assert client.post("/ingest/batch", files=[batch()[0], batch()[0]]).status_code == 422
    assert (
        client.post("/ingest/batch", files=[batch()[0], ("files", ("bad.txt", b"bad"))]).status_code
        == 400
    )
    assert active_version(main.make_config()) == before


def test_index_failure_preserves_previous_data(client, monkeypatch):
    before = client.post("/ingest/batch", files=batch()).json()["index_version"]
    count = 0

    def broken(texts):
        nonlocal count
        count += 1
        if count == 2:
            raise ValueError("model unavailable")
        return [[1.0, 0.0] for _ in texts]

    monkeypatch.setattr(local_search, "embed", broken)
    assert client.post("/ingest/batch", files=batch()).status_code == 422
    assert active_version(main.make_config()) == before
    assert query(client, QUESTION)["evidence"][0]["version"] == before


def test_snapshot_and_tenant_boundaries(client):
    client.post("/ingest/batch", files=batch())
    client.post("/ingest/batch", files=[batch()[0]])
    assert query(client, "XR20002")["route"] == "no_match"
    client.post("/ingest/batch", files=batch(), data={"tenant": "other"})
    assert query(client, QUESTION)["route"] == "no_match"


@pytest.mark.parametrize(
    ("citations", "route"),
    [(["[1]", "[2]"], "done"), (["[1]"], "evidence_only"), (["[8]"], "evidence_only")],
)
def test_langgraph_checks_each_part(client, monkeypatch, citations, route):
    client.post("/ingest/batch", files=batch())
    llm = FakeLLM()
    prompts = []

    def generate(prompt):
        prompts.append(prompt)
        if "[answer]" in prompt:
            n = 1 if "storage.docx" in prompt else 2
            refs = ["[1]"] if f"[{n}]" in citations else ["[8]"] if "[8]" in citations else []
            return json.dumps({"answer": f"response {n}", "citations": refs})
        return llm(prompt)

    monkeypatch.setattr(main, "make_llm", lambda _: generate)
    done = query(client, QUESTION, "chat")
    assert done["route"] == route
    assert len(done["evidence"]) == 2
    answers = [p for p in prompts if "[answer]" in p]
    assert "storage.docx" in answers[0] and "camera.docx" not in answers[0]
    if route == "done":
        assert "camera.docx" in answers[1] and "storage.docx" not in answers[1]
        assert done["citations"] == ["[1]", "[2]"]
        assert any(QUESTION in p and "response 2" in p for p in prompts if "[verify]" in p)
    else:
        assert not any("[verify]" in p for p in prompts)
    if citations == ["[1]"]:
        assert all("camera.docx" not in p for p in prompts if "[verify]" in p)


def test_ambiguous_reference_is_not_a_citation():
    docs = [
        {"doc_id": str(i + 10), "metadata": {"file": "shared"}, "content": str(i)} for i in range(6)
    ]
    assert not evidence_for(docs, ["shared"])
    assert not evidence_for(docs, ["[6]"])
    assert evidence_for(docs, ["[2]"])[0]["text"] == "1"


def test_supplement_only_after_uncertain_first_pass(client, monkeypatch):
    files = [document(f"{i}.docx", f"第 {i} 个录像设置。") for i in range(14)]
    assert client.post("/ingest/batch", files=files).is_success
    calls = []

    def rerank(_, texts):
        calls.append(len(texts))
        return ([-5.0] if len(calls) == 1 else [-1.0]) * len(texts)

    monkeypatch.setattr(local_search, "rerank", rerank)
    done = query(client, "如何录像")
    assert done["route"] == "search"
    assert calls == [12, 2]
    assert any(n["node"] == "supplement" for n in done["retrieval_steps"])


def test_numbered_case_boundaries(client):
    result = client.post(
        "/ingest/batch",
        files=[document("policy.docx", "XR11111 相机申请权限。\nXR22222 文件下载。")],
    )
    assert result.status_code == 200
    done = query(client, "XR11111")
    assert len(done["evidence"]) == 1 and done["evidence"][0]["block"] == 1
    assert "XR22222" not in done["evidence"][0]["text"]


def test_local_schema_is_call_specific_and_truncated_json_fails(monkeypatch):
    from app import llm

    config = main.make_config()
    config.structured_output = True
    config.ollama_base_url = "http://127.0.0.1:11434/v1"
    sent = []

    class Reply:
        def raise_for_status(self):
            return None

        def json(self):
            return {"response": "{}", "done_reason": "length"}

    def post(url, **kw):
        sent.append((url, kw))
        return Reply()

    monkeypatch.setattr(llm.httpx, "post", post)
    with pytest.raises(ValueError, match="Truncated"):
        llm.OllamaLLM(config)("[verify] check [answer]")
    url, options = sent[0]
    assert url.endswith("/api/generate") and not options["trust_env"]
    assert "pass" in options["json"]["format"]["properties"]
    config.ollama_base_url = "http://example.com/v1"
    with pytest.raises(ValueError, match="loopback"):
        llm.OllamaLLM(config)("[answer]")
    assert len(sent) == 1


def test_pending_review_returns_no_context_or_partial_answer(client, monkeypatch):
    client.post("/ingest/batch", files=batch())
    monkeypatch.setattr(
        main,
        "make_llm",
        lambda _: FakeLLM(intent='{"intent":"decision","confidence":1.0,"risk":"high"}'),
    )
    done = query(client, QUESTION, "chat")
    assert done["route"] == "pending_review"
    assert not done["evidence"] and not done["citations"]


def test_compact_multiquestion_verifies_combined_question_and_sources(client, monkeypatch):
    from dataclasses import replace

    original = main.make_config
    monkeypatch.setattr(
        main,
        "make_config",
        lambda: replace(original(), compact_generation=True, retrieval_first=True),
    )
    client.post("/ingest/batch", files=batch())
    prompts = []

    def llm(prompt):
        prompts.append(prompt)
        if "[intent]" in prompt:
            return '{"intent":"query","confidence":1,"risk":"normal"}'
        if "[answer]" in prompt:
            return '{"answer":"supported","citations":["[1]"]}'
        return '{"pass":true,"reason":"supported"}'

    monkeypatch.setattr(main, "make_llm", lambda _: llm)
    done = query(client, QUESTION, "chat")
    assert done["route"] == "done"
    checks = [p for p in prompts if "[verify]" in p]
    assert len(checks) == 1
    assert QUESTION in checks[0]
    assert "storage.docx" in checks[0] and "camera.docx" in checks[0]


def test_compact_verification_failure_keeps_evidence_only(client, monkeypatch):
    from dataclasses import replace

    original = main.make_config
    monkeypatch.setattr(
        main,
        "make_config",
        lambda: replace(original(), compact_generation=True, retrieval_first=True),
    )
    client.post("/ingest/batch", files=batch())

    def llm(prompt):
        if "[intent]" in prompt:
            return '{"intent":"query","confidence":1,"risk":"normal"}'
        if "[answer]" in prompt:
            return '{"answer":"supported","citations":["[1]"]}'
        return (
            '{"pass":false,"reason":"unsupported"}' if "camera.docx" in prompt else '{"pass":true}'
        )

    monkeypatch.setattr(main, "make_llm", lambda _: llm)
    assert query(client, QUESTION, "chat")["route"] == "evidence_only"


def test_high_risk_never_streams_candidate_evidence(client, monkeypatch):
    client.post("/ingest/batch", files=batch())
    monkeypatch.setattr(
        main,
        "make_llm",
        lambda _: FakeLLM(intent='{"intent":"decision","confidence":1,"risk":"high"}'),
    )
    raw = client.post("/chat", json={"question": QUESTION, "mode": "chat"}).text
    assert "event: evidence" not in raw
    assert "pending_review" in raw


def test_policy_guard_prevents_small_model_misclassification_and_preview(client, monkeypatch):
    from dataclasses import replace

    original = main.make_config
    monkeypatch.setattr(main, "make_config", lambda: replace(original(), retrieval_first=True))
    client.post("/ingest/batch", files=batch())

    def reject_call(_):
        raise AssertionError("Policy high risk must never reach model")

    monkeypatch.setattr(main, "make_llm", lambda _: reject_call)
    raw = client.post(
        "/chat", json={"question": "XR10001 的记录是否支持对当事人采取强制措施？", "mode": "chat"}
    ).text
    assert "pending_review" in raw
    assert "event: evidence" not in raw and "supported" not in raw


def test_sse_batch_keeps_sources_separate_and_still_verifies(client, monkeypatch):
    from dataclasses import replace

    from tests.test_batched_answers import BatchLLM

    original = main.make_config
    monkeypatch.setattr(
        main,
        "make_config",
        lambda: replace(
            original(),
            structured_output=True,
            retrieval_first=True,
            batch_generation=True,
            brief_verification=True,
        ),
    )
    client.post("/ingest/batch", files=batch())
    llm = BatchLLM(
        {
            "1": {"support": "1.1", "answer": "需要手动下载", "citations": ["[1]"]},
            "2": {"support": "2.1", "answer": "需要授权", "citations": ["[2]"]},
        }
    )
    monkeypatch.setattr(main, "make_llm", lambda _: llm)
    raw = client.post("/chat", json={"question": QUESTION, "mode": "chat"}).text
    done = json.loads(raw.strip().split("data: ")[-1])
    assert done["route"] == "done" and done["citations"] == ["[1]", "[2]"]
    assert llm.batch_calls == 1 and len(llm.verifications) == 1
    assert raw.index("event: evidence") < raw.index("event: answer")


def test_action_query_retries_only_the_missing_part(client, monkeypatch):
    client.post(
        "/ingest/batch", files=[document("manual.docx", "完成录制后手动保存。页面关闭后文件丢失。")]
    )
    calls = []

    def score(question, texts):
        calls.append(question)
        return [-5.0 if question.startswith("关页面") else 1.0] * len(texts)

    monkeypatch.setattr(local_search, "rerank", score)
    result = query(client, "完成录制后文件会保存吗？关页面前要注意什么？")
    assert result["route"] == "search" and result["evidence"][0]["parts"] == [1, 2]
    assert calls == ["完成录制后文件会保存吗", "关页面前要注意什么", "页面关闭前要注意什么"]
    assert result["parts"][1] == calls[1]
    assert [s["part"] for s in result["retrieval_steps"] if s["node"] == "rephrase"] == [2]


@pytest.mark.parametrize(
    ("question", "alternative"),
    [
        ("上传文件之后如何查看", "文件上传之后如何查看"),
        ("重启设备之前需要保存吗", "设备重启之前需要保存吗"),
        ("不关闭页面会怎样", None),
        ("关不掉页面时怎么办", None),
        ("导出XR99999之后怎么查看", None),
        ("删除文件", None),
    ],
)
def test_action_rewrite_preserves_constraints(question, alternative):
    from agentkit.data_platform.query_plan import alternate_action_query

    assert alternate_action_query(question) == alternative


def test_rephrasing_cannot_lower_thresholds_or_bypass_identifiers(client, monkeypatch):
    client.post("/ingest/batch", files=[document("manual.docx", "页面关闭后未保存资料将丢失。")])
    monkeypatch.setattr(local_search, "rerank", lambda q, t: [-4.0] * len(t))
    result = query(client, "关闭页面前怎么做")
    assert result["route"] == "no_match" and result["missing"] == [1]
    assert any(s["node"] == "rephrase" and s["accepted"] == 0 for s in result["retrieval_steps"])
    result = query(client, "关闭页面前怎么处理 XR99999")
    assert result["route"] == "no_match"
    assert all(s["node"] != "rephrase" for s in result["retrieval_steps"])


def test_exact_ids_do_not_queue_unrelated_model_work(client, monkeypatch):
    client.post("/ingest/batch", files=batch())
    for name in ("embed", "rerank"):
        monkeypatch.setattr(local_search, name, lambda *_: pytest.fail("unique ID lookup"))
    result = query(client, QUESTION)
    assert result["route"] == "search"
    assert [s["file"] for s in result["evidence"]] == ["storage.docx", "camera.docx"]
    assert query(client, "XR10001 和 XR99999")["route"] == "no_match"
    assert query(client, "XR99999")["route"] == "no_match"


def test_expansion_keeps_original_question_and_rechecks_relevance(client, monkeypatch):
    client.post("/ingest/batch", files=batch())

    def check(q, texts):
        return [1.0 if "音轨" in q and "录像" in t else -5.0 for t in texts]

    monkeypatch.setattr(local_search, "rerank", check)
    result = query(client, "为什么听不到声音？另外，XR20002 需要什么？")
    assert result["route"] == "search" and result["parts"][0] == "为什么听不到声音"
    assert any(s["node"] == "rephrase" for s in result["retrieval_steps"])
    assert (
        query(client, "为什么听不到声音，费用多少？另外，XR20002 需要什么？")["route"] == "no_match"
    )


def test_answer_cache_requires_fresh_intent_and_current_sources(client, monkeypatch):
    for key, val in {
        "RETRIEVAL_FIRST": "true",
        "STRUCTURED_OUTPUT": "true",
        "TEMPERATURE": "0",
        "VERIFIED_CACHE": "true",
    }.items():
        monkeypatch.setenv(key, val)
    client.post("/ingest/batch", files=batch())
    calls = []
    fake = FakeLLM(answer='{"answer":"需要授权","citations":["[1]"]}')

    def model(prompt):
        calls.append(prompt.split("]")[0].split("[")[-1])
        return fake(prompt)

    monkeypatch.setattr(main, "make_llm", lambda _: model)
    question = "XR20002 操作要求是什么？"

    def chat(**kwargs):
        raw = client.post("/chat", json={"question": question, **kwargs}).text
        return json.loads(raw.strip().split("data: ")[-1])

    assert not chat()["cached"]
    calls.clear()
    assert chat()["cached"] and calls == ["intent"]
    assert not chat(session_id="another")["cached"]
    assert not chat(refresh=True)["cached"]
    fake.intent = '{"intent":"decision","confidence":1,"risk":"high"}'
    previous = chat()
    assert previous["route"] == "pending_review" and not previous["evidence"]
    fake.intent = '{"intent":"query","confidence":1,"risk":"normal"}'
    client.post("/ingest/batch", files=[document("new.docx", "XR20002 操作记录更新。")])
    result = chat()
    assert not result["cached"] and result["evidence"][0]["file"] == "new.docx"


def test_cache_rejects_unverified_or_sensitive_data_and_expires(monkeypatch):
    from app import answer_cache

    now = [0]
    monkeypatch.setattr(answer_cache.time, "monotonic", lambda: now[0])
    cache = answer_cache.VerifiedAnswers(limit=1, ttl=10)
    record = {
        "route": "done",
        "risk": "normal",
        "verify_passed": True,
        "answer": "ok",
        "citations": ["[1]"],
        "docs": [{"content": "text", "metadata": {}}],
    }
    for change in (
        {"verify_passed": False},
        {"risk": "high"},
        {"degraded": True},
        {"answer": "example@example.org"},
        {"citations": []},
    ):
        cache.put(b"bad", record | change)
        assert not cache.get(b"bad")
    cache.put(b"a", record)
    cache.put(b"b", record)
    assert not cache.get(b"a") and cache.get(b"b")
    cache.discard(b"b")
    assert not cache.get(b"b")
    cache.put(b"b", record)
    now[0] = 10
    assert not cache.get(b"b")


def test_explicit_action_bonus_distinguishes_transfer_from_recording():
    from agentkit.data_platform.local_search import action_bonus

    query = "为什么视频传不上去"
    assert action_bonus(query, "录制时长限制") == 0
    assert action_bonus(query, "上传时长限制") > 0
    assert action_bonus("照片导不出来", "导入照片") == 0
    assert action_bonus("照片导不出来", "导出照片") > 0


@pytest.mark.parametrize(
    ("question", "opposite", "related"),
    [
        ("声音怎么比画面早", "动作比声音早一秒", "音轨比画面早一秒"),
        ("画面比音轨晚了", "音频明显滞后", "画面比声音晚一秒"),
        ("音频比字幕晚", "声音比画面早", "视频比声音早"),
        ("为什么播放到后半就停了", "只记录了开头", "后半记录故障"),
    ],
)
def test_direction_of_comparison_matters(question, opposite, related):
    assert local_search.context_bonus(question, opposite) < local_search.context_bonus(
        question, related
    )


def test_primary_mapping_survives_shared_secondary_matches(client, monkeypatch):
    client.post("/ingest/batch", files=batch())
    monkeypatch.setattr(local_search, "rerank", lambda q, ts: [4 if q[:2] in t else -1 for t in ts])
    search = local_search.LocalSearch()
    hit = search("录像怎么保存？相机如何开启？", main.make_config())
    assert len(hit) == 2
    for n, d in enumerate(hit, 1):
        assert d.metadata["primary_parts"] == [n]
        assert d.metadata["parts"] == [1, 2]


def test_operation_recall_never_weakens_source_or_relevance_gates(client, monkeypatch):
    client.post("/ingest/batch", files=batch())

    def rank(q, texts):
        return [2 if "历史版" in q and "录像" in t else -9 for t in texts]

    monkeypatch.setattr(local_search, "rerank", rank)
    question = "老版支持录两段一分钟的视频吗？相机 XR20002 如何开启？"
    done = query(client, question)
    assert done["route"] == "search"
    assert done["parts"][0] == "老版支持录两段一分钟的视频吗"
    assert any(x["node"] == "operation" and x["part"] == 1 for x in done["retrieval_steps"])
    assert query(client, question.replace("老版", "老版授权费"))["route"] == "no_match"
    assert query(client, question.replace("XR20002", "XR99999"))["route"] == "no_match"
    monkeypatch.setattr(local_search, "rerank", lambda q, ts: [-9] * len(ts))
    assert query(client, question)["route"] == "no_match"


def test_operation_expansion_keeps_duration_and_separates_transfer_type():
    from agentkit.data_platform.query_plan import detail_score, operation_query

    rewritten, cues = operation_query("老版放不了两段一分钟的录像")
    assert "60秒" in rewritten and "兼容" in rewritten and cues
    assert operation_query("一" * 65) == ("", ())
    q = "会不停把视频发出去吗"
    assert detail_score(q, "连续上传录像") > detail_score(q, "发送单张静帧")


def test_request_can_choose_summary_without_reusing_extractive_cache(client, monkeypatch):
    for key in (
        "RETRIEVAL_FIRST",
        "STRUCTURED_OUTPUT",
        "BATCH_GENERATION",
        "COMPACT_REFS",
        "VERIFIED_CACHE",
        "EXTRACTIVE_FIRST",
    ):
        monkeypatch.setenv(key, "true")
    monkeypatch.setenv("TEMPERATURE", "0")
    monkeypatch.setenv("OLLAMA_BASE_URL", "https://example.org/v1")
    assert client.get("/field/qa-status").json()["extractive_first"]
    client.post("/ingest/batch", files=batch())
    modes = []

    def model(config):
        modes.append(config.extractive_first)
        return FakeLLM(answer='{"answer":"需要授权","citations":["[1]"]}')

    monkeypatch.setattr(main, "make_llm", model)

    def send(summary):
        text = client.post(
            "/chat", json={"question": "XR20002 操作要求是什么？", "summary_only": summary}
        ).text
        return json.loads(text.strip().split("data: ")[-1])["cached"]

    assert not send(False)
    assert not send(True)
    assert send(False)
    assert send(True)
    assert modes == [True, False, True, False]


def test_skip_rejected_pairs_before_cpu_reranking(client, monkeypatch):
    client.post("/ingest/batch", files=batch())
    monkeypatch.setattr(local_search, "embed", lambda texts: [[0.0, 1.0] for t in texts])
    monkeypatch.setattr(local_search, "rerank", lambda *_: pytest.fail("below-threshold rerank"))
    done = query(client, "设备如何操作")
    assert done["route"] == "no_match"
    assert any(n.get("skipped") == 2 and n["pairs"] == 0 for n in done["retrieval_steps"])
    assert query(client, "XR10001")["route"] == "search"
