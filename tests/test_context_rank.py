"""Non-recording collections keep their own vocabulary, source and evidence gates."""

from collections import Counter

import pytest

from agentkit.common.config import RunConfig
from agentkit.data_platform import local_search as search
from agentkit.data_platform.context_rank import context_scores, use_recording_terms
from agentkit.data_platform.parser import _heading_level
from agentkit.data_platform.query_plan import grams


def test_profile_is_derived_from_active_document_frequency():
    assert use_recording_terms({"录制": 8}, 100)
    assert not use_recording_terms({"录制": 7}, 100)
    assert not use_recording_terms({"录制": 80}, 100, "general")
    assert use_recording_terms({}, 100, "recording")
    with pytest.raises(ValueError):
        use_recording_terms({}, 100, "unknown")


@pytest.mark.parametrize(
    "text", ["10 MB。", "30 秒后再试", "12.5 GiB", "500 项。", "3 个用户完成注册。"]
)
def test_quantity_is_not_a_heading(text):
    assert _heading_level(text) is None
    assert _heading_level("3 操作方法") == 1
    assert _heading_level("3.2 配置") == 2


def test_rare_compound_and_exact_field_get_context():
    rows = [
        {"text": "冷备集群的 QueueSize。", "file": "manual.docx"},
        {"text": "冷备集群的 QueueSizeLimit。", "file": "manual.docx"},
    ]
    tokens = [Counter(grams(r["text"])) for r in rows]
    freq = Counter(t for doc in tokens for t in doc)
    scores, _ = context_scores("如何设置冷备集群的 QueueSize", rows, tokens, freq, [0, 1])
    assert scores[0] > scores[1]


def test_passage_retrieval_keeps_original_source_and_gates(monkeypatch):
    import numpy as np

    body = "本节是背景介绍。" * 40 + "离线缓存容量上限为 512 MB。"
    rows = [{"file": "cache.docx", "chunk_id": "cache:p0:c1", "text": body, "nums": []}]
    tokens = [Counter(grams(body))]
    snapshot = (rows, np.array([[0.4, 0.1]]), tokens, Counter(tokens[0].keys()), [100], 100)
    monkeypatch.setattr(search, "snapshot", lambda *args: snapshot)
    query = "离线缓存容量上限是多少"
    retriever = search.LocalSearch()
    config = RunConfig(vocabulary_profile="general", threshold=0.5)

    def embed(texts):
        assert len(texts) == 1
        if texts[0] != query:
            assert "512 MB" in texts[0] and len(texts[0]) < 100
        return [[1.0, 0]]

    monkeypatch.setattr(search, "embed", embed)
    monkeypatch.setattr(
        search, "rerank", lambda q, t: [0 if "512 MB" in s and len(s) < 100 else -5 for s in t]
    )
    (hit,) = retriever(query, config)
    assert hit.content == body and hit.doc_id == "cache:p0:c1"
    assert retriever.events[0]["vocabulary"] == "general"
    assert not retriever(query + " XR33333", config)
    monkeypatch.setattr(search, "rerank", lambda q, t: [-8.0] * len(t))
    assert not retriever(query, config)
    monkeypatch.setattr(
        search, "embed", lambda texts: [[0.0, 1.0] if x == query else [1.0, 0.0] for x in texts]
    )
    monkeypatch.setattr(search, "rerank", lambda *args: pytest.fail("pre-filter missed"))
    assert not retriever(query, config)
