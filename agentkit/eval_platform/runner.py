"""批量跑批：独立 trace_id / 失败隔离 / 断点续跑 / QPS 限流。

规则（见 docs/TRAE_TASKS.md 第 4 段）：
- 被测入口通过参数注入（callable），评测中台不依赖 app 具体实现
- 每条用例分配独立 trace_id（写入传给入口的 RunConfig）
- 失败隔离：单条异常不中断整批，错误记入该条 CaseRun.error
- 断点续跑：resume_path 指向 JSONL 文件，已完成用例（含失败）不重复执行
- QPS 限流：相邻两次调用的起始间隔不小于 1/qps 秒
- 异常不吞：配置非法 / 续跑文件损坏抛 RunnerError
"""

from __future__ import annotations

import json
import time
from collections.abc import Callable
from dataclasses import asdict, dataclass, replace
from pathlib import Path

from agentkit.common.config import RunConfig
from agentkit.common.errors import RunnerError
from agentkit.common.result import RetrievalResult, RunResult
from agentkit.common.trace import TraceLogger, generate_trace_id
from agentkit.eval_platform.cases import EvalCase

# 被测入口签名：问题 + 配置 -> 运行结果
Entry = Callable[[str, RunConfig], RunResult]


@dataclass
class CaseRun:
    """单条用例的执行记录。"""

    case_id: str
    result: RunResult | None
    error: str | None
    elapsed_ms: int
    trace_id: str


def _serialize(run: CaseRun) -> dict:
    return {
        "case_id": run.case_id,
        "error": run.error,
        "elapsed_ms": run.elapsed_ms,
        "trace_id": run.trace_id,
        "result": asdict(run.result) if run.result is not None else None,
    }


def _deserialize(raw: dict) -> CaseRun:
    result = None
    data = raw.get("result")
    if data:
        docs = [RetrievalResult(**d) for d in (data.get("docs") or [])]
        result = RunResult(
            answer=data.get("answer"),
            docs=docs,
            citations=data.get("citations"),
            prompt_id=data.get("prompt_id"),
            trace_id=data.get("trace_id"),
            elapsed_ms=int(data.get("elapsed_ms") or 0),
            token_usage=data.get("token_usage") or {},
        )
    return CaseRun(
        case_id=raw["case_id"],
        result=result,
        error=raw.get("error"),
        elapsed_ms=int(raw.get("elapsed_ms") or 0),
        trace_id=raw.get("trace_id", ""),
    )


def _load_done(path: Path) -> dict[str, CaseRun]:
    """读取续跑文件，返回已完成用例（失败也算完成，避免无限重试）。"""
    done: dict[str, CaseRun] = {}
    if not path.exists():
        return done
    try:
        for line in path.read_text(encoding="utf-8").splitlines():
            line = line.strip()
            if not line:
                continue
            raw = json.loads(line)
            done[raw["case_id"]] = _deserialize(raw)
    except json.JSONDecodeError as exc:
        raise RunnerError(f"续跑文件损坏: {path.name}", cause=exc) from exc
    return done


def run_cases(
    cases: list[EvalCase],
    entry: Entry,
    config: RunConfig,
    *,
    qps: float | None = None,
    resume_path: str | Path | None = None,
    sleeper: Callable[[float], None] = time.sleep,
    clock: Callable[[], float] = time.perf_counter,
) -> list[CaseRun]:
    """批量执行用例，返回全部 CaseRun（含续跑恢复的部分）。"""
    logger = TraceLogger(trace_id=config.trace_id, node="runner")
    if qps is not None and qps <= 0:
        raise RunnerError("qps 必须为正数", trace_id=logger.trace_id)

    resume = Path(resume_path) if resume_path is not None else None
    done = _load_done(resume) if resume is not None else {}
    if resume is not None:
        resume.parent.mkdir(parents=True, exist_ok=True)

    interval = (1.0 / qps) if qps else 0.0
    last_start = 0.0
    runs: list[CaseRun] = []

    for case in cases:
        if case.case_id in done:
            runs.append(done[case.case_id])
            continue

        if interval and last_start:
            wait = interval - (clock() - last_start)
            if wait > 0:
                sleeper(wait)
        last_start = clock()

        trace_id = generate_trace_id()
        case_config = replace(config, trace_id=trace_id)
        started = clock()
        result: RunResult | None = None
        error: str | None = None
        try:
            result = entry(case.question, case_config)
        except Exception as exc:  # noqa: BLE001 - 失败隔离，单条异常不中断整批
            error = f"{type(exc).__name__}: {exc}"
            logger.warning("case failed", case_id=case.case_id, error=error)
        elapsed_ms = int((clock() - started) * 1000)

        run = CaseRun(
            case_id=case.case_id,
            result=result,
            error=error,
            elapsed_ms=elapsed_ms,
            trace_id=trace_id,
        )
        runs.append(run)
        if resume is not None:
            with resume.open("a", encoding="utf-8") as fh:
                fh.write(json.dumps(_serialize(run), ensure_ascii=False) + "\n")

    logger.info(
        "run done",
        total=len(runs),
        errors=sum(1 for r in runs if r.error),
        resumed=len(done),
        qps=qps,
    )
    return runs
