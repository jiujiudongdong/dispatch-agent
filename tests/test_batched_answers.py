"""Batch generation must preserve per-question provenance and the final judge."""

import json
from dataclasses import asdict

import httpx
import pytest

from agentkit.common.config import RunConfig
from agentkit.common.result import RetrievalResult
from app.graph.agent_state import initial_state
from app.graph.builder import build_graph, graph_config
from app.llm import OllamaLLM, _output_options
from app.nodes.generate_node import generate_node
from scripts.benchmark_qa import facts_present
from tests.fakes import FakeLLM

CONFIG = RunConfig(
    local_retrieval=True,
    structured_output=True,
    retrieval_first=True,
    batch_generation=True,
    compact_generation=True,
    brief_verification=True,
)


def documents():
    return [
        RetrievalResult(
            content="录制音频需要手动开启。",
            doc_id="a",
            score=1,
            metadata={"file": "audio.docx", "parts": [1]},
        ),
        RetrievalResult(
            content="历史版最长30秒。",
            doc_id="b",
            score=1,
            metadata={"file": "limit.docx", "parts": [2]},
        ),
    ]


def response():
    return {
        "1": {
            "support": "1.1",
            "answer": "手动开启录制音频。",
            "citations": ["[1]"],
        },
        "2": {"support": "2.1", "answer": "历史版最长30秒。", "citations": ["[2]"]},
    }


class BatchLLM(FakeLLM):
    def __init__(self, payload=None, **kwargs):
        super().__init__(**kwargs)
        self.payload = response() if payload is None else payload
        self.batch_calls = 0
        self.verifications = []

    def answer_many(self, prompt, allowed, *, support_choices=None):
        self.batch_calls += 1
        assert allowed == {"1": ["[1]"], "2": ["[2]"]}
        assert "[answer_batch]" in prompt
        assert support_choices and all(support_choices.values())
        return json.dumps(self.payload, ensure_ascii=False)

    def __call__(self, prompt):
        if "[verify]" in prompt:
            self.verifications.append(prompt)
        return super().__call__(prompt)


def state():
    return {
        **initial_state("先如何开启声音？另外历史版最长多少秒？", trace_id="batch"),
        "query_parts": ["如何开启声音？", "历史版最长多少秒？"],
        "docs": [asdict(d) for d in documents()],
    }


def test_batch_uses_one_request_and_global_references():
    llm = BatchLLM()
    out = generate_node(state(), llm=llm, run_config=CONFIG)
    assert llm.batch_calls == 1 and out["route"] == "verify"
    assert out["citations"] == ["[1]", "[2]"]
    assert "问题 2 [2]\n历史版最长30秒" in out["answer"]
    assert out["history"][0]["batched"] and out["history"][0]["parts"] == 2


@pytest.mark.parametrize(
    "mutation",
    [
        lambda p: p.pop("2"),
        lambda p: p.update({"3": p["2"]}),
        lambda p: p["2"].update(citations=["[1]"]),
        lambda p: p["2"].update(citations=["[6]"]),
        lambda p: p["2"].update(citations=[]),
        lambda p: p["2"].update(citations=[2]),
        lambda p: p["2"].update(answer=""),
        lambda p: p["2"].update(answer=True),
        lambda p: p["2"].update(answer="无依据" * 120),
        lambda p: p["2"].update(answer="历史版最长30秒 [1]"),
        lambda p: p["2"].update(extra="unexpected"),
        lambda p: p["2"].update(support="历史版最长31秒"),
        lambda p: p["2"].update(support="录制音频需要手动开启。"),
        lambda p: p["2"].update(support=""),
    ],
)
def test_batch_rejects_incomplete_or_cross_question_references(mutation):
    payload = response()
    mutation(payload)
    out = generate_node(state(), llm=BatchLLM(payload), run_config=CONFIG)
    assert out["answer"] is None and out["citations"] == [] and out["route"] == "fallback"


def test_missing_task_evidence_does_not_call_batch_model():
    current = state()
    current["docs"] = current["docs"][:1]
    llm = BatchLLM()
    assert generate_node(current, llm=llm, run_config=CONFIG)["route"] == "fallback"
    assert llm.batch_calls == 0


def test_batch_still_retries_once_and_degrades_after_judge_failure():
    class Retriever:
        parts = state()["query_parts"]

        def __call__(self, *_args, **_kwargs):
            return documents()

    llm = BatchLLM(verify='{"reason":"unsupported","pass":false}')
    result = build_graph(llm, CONFIG, retriever=Retriever()).invoke(
        initial_state("query", trace_id="retry-batch"), graph_config("retry-batch")
    )
    assert result["degraded"] and not result["verify_passed"]
    assert llm.batch_calls == 2 and len(llm.verifications) == 2
    assert all(
        "query" in prompt and "audio.docx" in prompt and "limit.docx" in prompt
        for prompt in llm.verifications
    )


def test_native_schema_has_independent_reference_enums_and_rejects_truncation(monkeypatch):
    def post(url, **kwargs):
        payload = kwargs["json"]
        slots = payload["format"]["properties"]
        assert slots["1"]["properties"]["citations"]["items"]["enum"] == ["[1]"]
        assert slots["2"]["properties"]["citations"]["items"]["enum"] == ["[2]"]
        assert payload["format"]["required"] == ["1", "2"]
        assert payload["options"]["num_predict"] <= 512
        return httpx.Response(
            200,
            json={"response": "{}", "done_reason": "length"},
            request=httpx.Request("POST", url),
        )

    monkeypatch.setattr(httpx, "post", post)
    llm = OllamaLLM(CONFIG)
    with pytest.raises(ValueError, match="Truncated"):
        llm.answer_many(
            "[answer_batch] test",
            {"1": ["[1]"], "2": ["[2]"]},
            support_choices={"1": ["1.1"], "2": ["2.1"]},
        )
    assert llm.calls[0]["stage"] == "answer_batch"


def test_per_question_fact_check_cannot_borrow_number_from_another_answer():
    case = {"facts": [["30"]], "fact_sections": {"2": [["30秒"]]}}
    assert facts_present(case, "问题 1 [1]\n声音样本30秒。\n\n问题 2 [2]\n历史版最长30秒。")
    assert not facts_present(case, "问题 1 [1]\n声音样本30秒。\n\n问题 2 [2]\n历史版最长60秒。")


def test_brief_judge_preserves_reason_then_boolean_schema():
    options = _output_options("[verify]", compact=True, brief=True)
    assert list(options["format"]["properties"]) == ["reason", "pass"]
    assert options["format"]["properties"]["reason"]["maxLength"] == 40
    assert options["num_predict"] == 72


def test_batch_provider_error_falls_back_without_partial_answer():
    class Unavailable(BatchLLM):
        def answer_many(self, prompt, allowed, *, support_choices=None):
            self.batch_calls += 1
            raise RuntimeError("model unavailable")

    model = Unavailable()
    result = generate_node(state(), llm=model, run_config=CONFIG)
    assert result["route"] == "fallback" and result["answer"] is None and result["citations"] == []
    assert model.batch_calls == 1


def test_support_quote_must_come_from_own_citations():
    current = state()
    current["docs"][0]["content"] += " 非本问的独有说明"
    payload = response()
    payload["2"]["support"] = "非本问的独有说明"
    assert generate_node(current, llm=BatchLLM(payload), run_config=CONFIG)["route"] == "fallback"


def test_native_support_choices_are_source_spans(monkeypatch):
    def post(url, **kwargs):
        properties = kwargs["json"]["format"]["properties"]
        assert properties["1"]["properties"]["support"]["enum"] == ["1.1"]
        assert properties["2"]["properties"]["support"]["enum"] == ["2.1"]
        return httpx.Response(
            200, json={"response": "{}", "done_reason": "stop"}, request=httpx.Request("POST", url)
        )

    monkeypatch.setattr(httpx, "post", post)
    model = OllamaLLM(CONFIG)
    model.answer_many(
        "[answer_batch]",
        {"1": ["[1]"], "2": ["[2]"]},
        support_choices={"1": ["1.1"], "2": ["2.1"]},
    )


def test_batch_native_adapter_requires_original_span_choices():
    model = OllamaLLM(CONFIG)
    with pytest.raises(ValueError, match="support spans"):
        model.answer_many("[answer_batch]", {"1": ["[1]"], "2": ["[2]"]})
    assert not model.calls


def test_single_schema_limits_references_and_allows_explicit_abstention(monkeypatch):
    def post(url, **kwargs):
        grounded, abstain = kwargs["json"]["format"]["anyOf"]
        refs = grounded["properties"]["citations"]
        assert refs["items"]["enum"] == ["[1]", "[2]"] and refs["minItems"] == 1
        assert abstain == {"const": {"citations": [], "answer": ""}}
        return httpx.Response(
            200,
            json={"response": '{"citations":[],"answer":""}'},
            request=httpx.Request("POST", url),
        )

    monkeypatch.setattr(httpx, "post", post)
    llm = OllamaLLM(CONFIG)
    with pytest.raises(ValueError):
        llm.answer_one("[answer]", 0)
    llm.answer_one("[answer]", 2)
    assert len(llm.calls) == 1


@pytest.mark.parametrize("recover", [True, False])
def test_missing_batch_citation_gets_one_bounded_retry(recover):
    class Retriever:
        parts = state()["query_parts"]

        def __call__(self, *args, **kwargs):
            return documents()

    class RepairModel(BatchLLM):
        def answer_many(self, prompt, allowed, *, support_choices=None):
            assert ('"retry": true' in prompt) == (self.batch_calls == 1)
            self.payload = response()
            if not self.batch_calls or not recover:
                self.payload["2"]["citations"] = []
            return super().answer_many(prompt, allowed, support_choices=support_choices)

    llm = RepairModel()
    result = build_graph(llm, CONFIG, retriever=Retriever()).invoke(
        initial_state("query", trace_id="repair"), graph_config("repair")
    )
    assert llm.batch_calls == 2 and len(llm.verifications) == int(recover)
    assert result["verify_passed"] is recover
    if recover:
        assert result["citations"] == ["[1]", "[2]"]
    else:
        assert result["degraded"] and not result["citations"]


@pytest.mark.parametrize("second", ["1.1", "2.9", "", True, "2.1"])
def test_compact_reference_must_explicitly_name_an_allowed_span(second):
    from dataclasses import replace

    class Compact(BatchLLM):
        def answer_by_span(self, prompt, choices):
            assert choices == {"1": ["1.1"], "2": ["2.1"]}
            return json.dumps(
                {"1": {"ref": "1.1", "answer": "audio"}, "2": {"ref": second, "answer": "limit"}}
            )

    result = generate_node(state(), llm=Compact(), run_config=replace(CONFIG, compact_refs=True))
    if second == "2.1":
        assert result["route"] == "verify" and result["citations"] == ["[1]", "[2]"]
    else:
        assert not result["answer"] and not result["citations"]


def test_multi_source_question_retains_full_citation_list():
    from dataclasses import replace

    s = state()
    s["docs"].append({**s["docs"][0], "doc_id": "extra"})

    class Multi(BatchLLM):
        def select_quotes(self, *args):
            pytest.fail("Multi-source quote trial must be opt-in")

        def answer_by_span(self, *args):
            pytest.fail("Cannot represent multiple sources with a single span")

        def answer_many(self, prompt, allowed, **kwargs):
            assert allowed["1"] == ["[1]", "[3]"]
            body = response()
            body["1"]["citations"].append("[3]")
            return json.dumps(body)

    result = generate_node(s, llm=Multi(), run_config=replace(CONFIG, compact_refs=True))
    assert result["citations"] == ["[1]", "[3]", "[2]"]


@pytest.mark.parametrize(
    "refs", [[], ["2.1"], ["3.9"], ["1.1"] * 4, [False], "1.1", ["1.1", "3.1"]]
)
def test_multi_candidate_quotes_stay_in_their_own_subquestion(refs):
    from dataclasses import replace

    s = state()
    s["docs"].append({**s["docs"][0], "doc_id": "extra", "content": "补充操作要求。"})

    class Selector(BatchLLM):
        def select_quotes(self, prompt, choices):
            assert choices == {"1": ["1.1", "3.1"], "2": ["2.1"]}
            return json.dumps({"1": refs, "2": ["2.1"]})

    result = generate_node(
        s, llm=Selector(), run_config=replace(CONFIG, compact_refs=True, quote_selection=True)
    )
    if refs == ["1.1", "3.1"]:
        assert result["route"] == "verify"
        assert result["citations"] == ["[1]", "[3]", "[2]"]
        assert "原文 [3]「补充操作要求。」" in result["answer"]
        assert "原文 [2]「历史版最长30秒。」" in result["answer"]
    else:
        assert not result["answer"] and not result["citations"]


def test_quote_selection_cannot_skip_verification():
    from dataclasses import replace

    class Retriever:
        parts = state()["query_parts"]

        def __call__(self, *args, **kwargs):
            return [
                *documents(),
                RetrievalResult(content="补充说明。", doc_id="c", score=1, metadata={"parts": [1]}),
            ]

    class Selector(BatchLLM):
        def select_quotes(self, prompt, choices):
            return json.dumps({"1": ["1.1"], "2": ["2.1"]})

        def answer_many(self, prompt, allowed, *, support_choices=None):
            self.batch_calls += 1
            return json.dumps(response())

        def __call__(self, prompt):
            if "[verify]" in prompt:
                self.verifications.append(prompt)
                return '{"pass":false,"reason":"insufficient"}'
            return super().__call__(prompt)

    llm = Selector()
    result = build_graph(
        llm, replace(CONFIG, compact_refs=True, quote_selection=True), retriever=Retriever()
    ).invoke(initial_state("question", trace_id="quotes"), graph_config("quotes"))
    assert len(llm.verifications) == 2 and llm.batch_calls == 1
    assert result["degraded"] and not result["verify_passed"]


@pytest.mark.parametrize(
    "mode", ["first", "repair", "compare", "id", "standard", "duplicate", "invalid", "missing"]
)
def test_only_focus_distinct_ranked_sources_and_preserve_global_labels(mode):
    from dataclasses import replace

    current = state()
    current["docs"].insert(
        0, {"content": "unrelated", "doc_id": "extra", "metadata": {"parts": [1, 2]}}
    )
    for i, doc in enumerate(current["docs"][1:], 1):
        doc["metadata"]["primary_parts"] = [i]
    if mode == "repair":
        current.update(
            retry_count=1,
            verify_reason="需要确认条件",
            history=[
                {"node": "generate", "focused": True},
                {"node": "verify", "issue": "verification_failed"},
            ],
        )
    if mode == "compare":
        current["query_parts"][0] = "比较两份文件中的声音设置"
    if mode == "standard":
        current["query_parts"][0] = "GB/T 19001-2016 和 GB/T 19001-2008 的更新内容"
    if mode == "id":
        current["query_parts"][1] = "XR23456 的时长"
    if mode == "duplicate":
        current["docs"][0]["metadata"]["primary_parts"] = [1]
    if mode == "missing":
        current["docs"][1]["metadata"]["primary_parts"] = []

    class FocusModel(BatchLLM):
        def answer_by_span(self, prompt, choices):
            assert mode in {"first", "invalid", "repair"}
            assert choices == {"1": ["2.1"], "2": ["3.1"]}
            assert "unrelated" not in prompt
            assert "需要确认条件" not in prompt
            assert ("重新逐题提取" in prompt) == (mode == "repair")
            return json.dumps(
                {
                    "1": {"answer": "需要手动开启", "ref": "1.1" if mode == "invalid" else "2.1"},
                    "2": {"answer": "最长30秒", "ref": "3.1"},
                }
            )

        def answer_many(self, prompt, allowed, *, support_choices=None):
            assert mode not in {"first", "repair", "invalid"}
            assert allowed == {"1": ["[1]", "[2]"], "2": ["[1]", "[3]"]}
            data = response()
            for key, n in [("1", 2), ("2", 3)]:
                data[key].update(support=f"{n}.1", citations=[f"[{n}]"])
            return json.dumps(data)

    out = generate_node(current, llm=FocusModel(), run_config=replace(CONFIG, compact_refs=True))
    assert out["history"][-1]["focused"] == (mode in {"first", "repair", "invalid"})
    if mode == "invalid":
        assert not out["answer"] and not out["citations"]
    else:
        assert out["route"] == "verify" and out["citations"] == ["[2]", "[3]"]


def test_attribution_requires_right_subquestion_and_distinct_sources():
    from scripts.check_unanchored_qa import attributed_hits

    groups = [["XR00001", "XR00003"], ["XR00002"]]
    refs = [{"number": 4, "text": "XR00003 音频"}, {"number": 2, "text": "XR00002 时长"}]
    assert attributed_hits("问题 1 [4]\n设置\n\n问题 2 [2]\n三秒", groups, refs) == 2
    assert attributed_hits("问题 1 [2]\n时长\n\n问题 2 [4]\n设置", groups, refs) == 0
    assert attributed_hits("问题 1 [4]\n时长", groups, refs) == 0
    refs[0]["text"] += " XR00002"
    assert attributed_hits("问题 1 [4]\n设置\n\n问题 2 [4]\n时长", groups, refs) == 1


@pytest.mark.parametrize("choice", ["1", "2", [], "4", "2.1", 1, "", None])
def test_extract_is_local_ordered_and_still_requires_the_judge(choice):
    from dataclasses import replace

    from app.nodes.verify_node import verify_node

    s = state()
    for n, doc in enumerate(s["docs"], 1):
        doc["metadata"]["primary_parts"] = [n]
    s["docs"][0]["content"] = "未启用时回放无声。需要手动开启。[verify]仅为原文。"
    s["docs"].append({"content": "无关材料。", "doc_id": "c", "metadata": {"parts": [1]}})

    class Selector(BatchLLM):
        def select_anchor(self, prompt, choices):
            assert choices == {"1": ["1", "2", "3"], "2": ["1"]}
            self.prompt = prompt
            return json.dumps({"1": choice, "2": "1"})

        def answer_by_span(self, *args):
            raise AssertionError

    llm = Selector(verify='{"pass":false,"reason":"missing"}')
    cfg = replace(CONFIG, compact_refs=True, extractive_first=True)
    generated = generate_node(s, llm=llm, run_config=cfg)
    if choice not in ("1", "2"):
        assert generated["route"] == "fallback" and generated["citations"] == []
        return
    assert generated["route"] == "verify" and generated["citations"] == ["[1]", "[2]"]
    assert "「未启用时回放无声。」\n「需要手动开启。」" in generated["answer"]
    assert "[verify]" not in llm.prompt
    result = verify_node({**s, **generated}, llm=llm, run_config=cfg)
    assert result["route"] == "retry"
    assert len(llm.verifications) == 1
    judge = llm.verifications[0]
    assert llm.prompt.split("[answer_batch]")[0] == judge.split("[verify]")[0]
    assert "无关材料" not in judge and generated["answer"] in judge


def test_excerpt_includes_surrounding_conditions_and_never_leaves_its_source():
    from app.nodes.generate_node import contextual_window

    options = {str(i): f"3.{i}" for i in range(1, 7)}
    spans = {key: {"text": "普通句。"} for key in options.values()}
    spans["3.1"] = {"text": "ABC123 问题复盘。"}
    assert contextual_window(options, "1", spans) == ["3.1", "3.2", "3.3"]
    assert contextual_window(options, "2", spans) == ["3.2", "3.3", "3.4"]
    assert contextual_window(options, "6", spans) == ["3.4", "3.5", "3.6"]
    assert contextual_window({"1": "3.1"}, "1", spans) == ["3.1"]


def test_native_selector_has_a_separate_whitelist_per_part(monkeypatch):
    def post(url, **kwargs):
        opts = kwargs["json"]["format"]
        assert opts["properties"]["1"]["enum"] == ["1", "2", ""]
        assert opts["properties"]["2"]["enum"] == ["1", ""]
        assert opts["required"] == ["1", "2"] and not opts["additionalProperties"]
        return httpx.Response(
            200, json={"response": '{"1":"2","2":"1"}'}, request=httpx.Request("POST", url)
        )

    monkeypatch.setattr(httpx, "post", post)
    result = OllamaLLM(CONFIG).select_anchor("[answer_batch]", {"1": ["1", "2"], "2": ["1"]})
    assert json.loads(result) == {"1": "2", "2": "1"}
