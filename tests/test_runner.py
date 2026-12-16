"""runner 单元测试：入口注入、失败隔离、断点续跑、QPS 限流。"""

from __future__ import annotations

import pytest

from agentkit.common.config import RunConfig
from agentkit.common.errors import RunnerError
from agentkit.common.result import RunResult
from agentkit.eval_platform.cases import EvalCase
from agentkit.eval_platform.runner import run_cases


def _ok_entry(question: str, config: RunConfig) -> RunResult:
    return RunResult(answer=f"答:{question}", trace_id=config.trace_id)


def _cases(n: int = 3) -> list[EvalCase]:
    return [EvalCase(f"c{i}", "基础", f"q{i}") for i in range(1, n + 1)]


def test_runs_all_with_independent_trace_ids():
    runs = run_cases(_cases(), _ok_entry, RunConfig())
    assert len(runs) == 3
    assert {r.trace_id for r in runs} == {r.trace_id for r in runs}
    assert len({r.trace_id for r in runs}) == 3
    assert all(r.error is None for r in runs)
    assert all(r.result is not None for r in runs)
    assert runs[0].result.answer == "答:q1"


def test_failure_isolation():
    def entry(question: str, config: RunConfig) -> RunResult:
        if question == "q2":
            raise RuntimeError("boom")
        return RunResult(answer="ok")

    runs = run_cases(_cases(), entry, RunConfig())
    assert len(runs) == 3
    by_id = {r.case_id: r for r in runs}
    assert by_id["c2"].error is not None
    assert "RuntimeError" in by_id["c2"].error
    assert by_id["c1"].error is None
    assert by_id["c3"].error is None


def test_resume_skips_completed(tmp_path):
    resume = tmp_path / "resume.jsonl"
    cfg = RunConfig()
    first = run_cases(_cases(2), _ok_entry, cfg, resume_path=resume)
    assert len(first) == 2

    calls: list[str] = []

    def counting_entry(question: str, config: RunConfig) -> RunResult:
        calls.append(question)
        return RunResult(answer=f"答:{question}")

    second = run_cases(_cases(3), counting_entry, cfg, resume_path=resume)
    assert calls == ["q3"]  # 只执行未完成的用例
    assert len(second) == 3
    # 已完成结果从文件恢复
    assert second[0].result is not None
    assert second[0].result.answer == "答:q1"


def test_resume_restores_failed_case_as_done(tmp_path):
    resume = tmp_path / "resume.jsonl"

    def failing_entry(question: str, config: RunConfig) -> RunResult:
        raise RuntimeError("boom")

    run_cases(_cases(1), failing_entry, RunConfig(), resume_path=resume)

    calls: list[str] = []

    def counting_entry(question: str, config: RunConfig) -> RunResult:
        calls.append(question)
        return RunResult(answer="ok")

    runs = run_cases(_cases(1), counting_entry, RunConfig(), resume_path=resume)
    assert calls == []  # 失败即终态，不重复执行
    assert runs[0].error is not None


def test_qps_limits_interval():
    sleeps: list[float] = []

    def fake_sleeper(seconds: float) -> None:
        sleeps.append(seconds)

    runs = run_cases(_cases(3), _ok_entry, RunConfig(), qps=2, sleeper=fake_sleeper)
    assert len(runs) == 3
    assert len(sleeps) == 2  # 后两条各等一次
    assert all(s > 0 for s in sleeps)


def test_invalid_qps_raises():
    with pytest.raises(RunnerError):
        run_cases(_cases(1), _ok_entry, RunConfig(), qps=0)


def test_entry_receives_case_trace_id():
    seen: list[str] = []

    def entry(question: str, config: RunConfig) -> RunResult:
        seen.append(config.trace_id)
        return RunResult(answer="ok")

    runs = run_cases(_cases(2), entry, RunConfig(trace_id="base-trace"))
    assert seen == [r.trace_id for r in runs]
    assert all(t != "base-trace" for t in seen)  # 每条独立 trace_id，不复用基准值
