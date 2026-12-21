"""FastAPI 入口：/ingest 入库、/chat SSE 问答、/eval/run 评测。

统一错误结构：{"error": {"message": str, "trace_id": str}}。
异常一律转人话，禁止透传 500 堆栈；每接口记录 trace_id（可透传，缺省自动生成）。
"""

from __future__ import annotations

import json
import uuid
from pathlib import Path

from fastapi import FastAPI, File, Form, Request, UploadFile
from fastapi.responses import JSONResponse, StreamingResponse
from fastapi.staticfiles import StaticFiles
from pydantic import BaseModel
from qdrant_client import QdrantClient

from agentkit.common.config import RunConfig
from agentkit.common.errors import AgentKitError, VersionError
from agentkit.common.platform import Ledger
from agentkit.common.result import RetrievalResult, RunResult
from agentkit.common.trace import generate_trace_id
from agentkit.data_platform.catalog import record_document
from agentkit.data_platform.chunker import chunk_document
from agentkit.data_platform.indexer import OllamaEmbedder, build_index
from agentkit.data_platform.parser import parse_document
from agentkit.data_platform.quality import score_chunks
from agentkit.data_platform.tagger import tag_chunks
from agentkit.data_platform.version import (
    activate_version,
    active_version,
    generate_version,
    register_version,
)
from agentkit.eval_platform.cases import load_cases
from agentkit.eval_platform.history import record_run, thresholds_for
from agentkit.eval_platform.metrics import compute_metrics, metrics_to_dict
from agentkit.eval_platform.report import write_report
from agentkit.eval_platform.runner import run_cases
from agentkit.risk_platform import Violation, audit, check_text, read_upload, redact, validate_id
from agentkit.risk_platform.documents import case_file, check_document, check_parsed
from api.field import mount_field
from api.platform import mount_platform
from app.field import check_question, guide_answer
from app.graph.agent_state import initial_state
from app.graph.builder import build_graph, graph_config
from app.llm import OllamaLLM

app = FastAPI(title="Dispatch Agent · AR 现场记录与规范问答", version="0.2.0-alpha.1")

_DEMO_DIR = Path(__file__).resolve().parent.parent / "demo"
if _DEMO_DIR.exists():
    app.mount("/demo", StaticFiles(directory=str(_DEMO_DIR), html=True), name="demo")


# ---------- 可替换工厂（测试注入 Fake，生产走真实实现） ----------
def make_config() -> RunConfig:
    return RunConfig()


mount_platform(app, lambda: Ledger(make_config().sqlite_path))
mount_field(app, lambda: Ledger(make_config().sqlite_path))
EVAL_DIR = Path(__file__).resolve().parents[1] / "data" / "eval"


def _deny(ledger, trace, operation, exc):
    audit(ledger, trace, operation, "blocked", exc.code)
    return _error(exc.status, exc.message, trace)


def _protect_result(result: dict, ledger: Ledger, trace: str, operation: str) -> dict:
    if result.get("__interrupt__") or result.get("risk") == "high":
        audit(ledger, trace, operation, "review", "HUMAN_REQUIRED")
        return {"route": "pending_review", "answer": None, "citations": []}
    output = {key: result.get(key) for key in ("answer", "citations")}
    safe = redact(output)
    if safe != output:
        audit(ledger, trace, operation, "masked", "SENSITIVE_OUTPUT")
    elif operation == "chat":
        audit(ledger, trace, operation, "allowed", "OK")
    return result | safe


def make_llm(config: RunConfig):
    return OllamaLLM(config)


def make_embedder(config: RunConfig):
    return OllamaEmbedder(config)


def make_qdrant(config: RunConfig) -> QdrantClient:
    return QdrantClient(path=config.qdrant_path)


def make_retriever():
    """返回 None 表示使用数据中台默认 retriever。"""
    return None


def _error(status_code: int, message: str, trace_id: str) -> JSONResponse:
    return JSONResponse(
        status_code=status_code,
        content={"error": {"message": message, "trace_id": trace_id}},
    )


@app.exception_handler(AgentKitError)
async def _handle_agentkit_error(request: Request, exc: AgentKitError) -> JSONResponse:
    trace_id = getattr(request.state, "trace_id", None) or exc.trace_id or generate_trace_id()
    return _error(400, exc.message, trace_id)


@app.exception_handler(Exception)
async def _handle_unexpected(request: Request, exc: Exception) -> JSONResponse:
    trace_id = getattr(request.state, "trace_id", None) or generate_trace_id()
    return _error(500, "服务内部错误，请稍后重试", trace_id)


# ---------- /ingest ----------
@app.post("/ingest")
async def ingest(
    request: Request,
    file: UploadFile = File(...),  # noqa: B008 - FastAPI 依赖注入惯例
    tenant: str = Form("default"),  # noqa: B008 - FastAPI 依赖注入惯例
):
    trace_id = generate_trace_id()
    request.state.trace_id = trace_id
    config = make_config()
    config.trace_id = trace_id

    ledger = Ledger(config.sqlite_path)
    try:
        validate_id(tenant)
        suffix, content = await read_upload(file, {".pdf", ".docx"})
        check_document(content, suffix)
        check_text(file.filename or "")
        doc = parse_document(Path(file.filename).name, config, content=content)
        check_parsed(doc)
        chunks = chunk_document(doc, config)
        if not chunks:
            raise Violation("EMPTY_DOCUMENT", "未检测到可索引内容", 422)
        scores = score_chunks(chunks, config)
        tagged = tag_chunks(chunks, config)
        version = generate_version()
        try:
            register_version(version, config)
        except VersionError:
            version = f"{version}_{uuid.uuid4().hex[:4]}"
            register_version(version, config)

        client = make_qdrant(config)
        try:
            stats = build_index(
                tagged,
                config,
                version,
                tenant=tenant,
                embedder=make_embedder(config),
                client=client,
            )
        finally:
            client.close()
        if not stats.indexed:
            raise Violation("EMPTY_INDEX", "未生成可用索引，保留原版本", 422)
        activate_version(version, config)
        summary = record_document(ledger, trace_id, version, content, scores, stats.indexed)
        audit(ledger, trace_id, "ingest", "allowed", "OK")
    except Violation as exc:
        return _deny(ledger, trace_id, "ingest", exc)
    except AgentKitError:
        audit(ledger, trace_id, "ingest", "error", "INGEST_FAILED")
        return _error(422, "文档解析或建索引失败", trace_id)
    except Exception:
        audit(ledger, trace_id, "ingest", "error", "INGEST_ERROR")
        return _error(500, "入库失败，请稍后重试", trace_id)

    return {
        "trace_id": trace_id,
        "index_version": version,
        "chunks": stats.indexed,
        "skipped_parents": stats.skipped,
        "rejected": summary["rejected"],
        "quality": summary["quality"],
    }


# ---------- /chat ----------
class ChatRequest(BaseModel):
    question: str
    session_id: str = "default"
    trace_id: str | None = None


def _sse(event: str, payload: dict) -> str:
    return f"event: {event}\ndata: {json.dumps(payload, ensure_ascii=False)}\n\n"


@app.post("/chat")
def chat(request: Request, req: ChatRequest):
    config = make_config()
    ledger = Ledger(config.sqlite_path)
    trace_id = generate_trace_id()
    try:
        if req.trace_id is not None:
            validate_id(req.trace_id)
            trace_id = req.trace_id
        validate_id(req.session_id)
        if not req.question.strip() or len(req.question) > 4000:
            raise Violation("QUESTION_LENGTH", "问题不能为空且不超过 4000 字", 422)
        check_question(req.question)
    except Violation as exc:
        return _deny(ledger, trace_id, "chat", exc)
    request.state.trace_id = trace_id
    config.trace_id = trace_id

    def event_stream():
        try:
            local = guide_answer(req.question)
            if local:
                audit(ledger, trace_id, "chat", "allowed", "LOCAL_GUIDE")
                yield _sse("answer", {"delta": local})
                yield _sse(
                    "done",
                    {"trace_id": trace_id, "route": "guide", "citations": ["本机原型操作指南"]},
                )
                return
            retriever = make_retriever()
            if retriever is None and not active_version(config):
                audit(ledger, trace_id, "chat", "no_match", "NO_INDEX")
                yield _sse(
                    "answer",
                    {
                        "delta": "当前没有可用的规范依据。请先在「文档与评测」导入已授权的规范，或联系值班人员人工复核。"
                    },
                )
                yield _sse("done", {"trace_id": trace_id, "route": "no_match", "citations": []})
                return
            graph = build_graph(make_llm(config), config, retriever=retriever)
            result = graph.invoke(
                initial_state(req.question, trace_id=trace_id),
                graph_config(req.session_id),
            )
            result = _protect_result(result, ledger, trace_id, "chat")
            for item in result.get("history", []):
                yield _sse(
                    "node",
                    {"node": item["node"], "elapsed_ms": item["elapsed_ms"]},
                )
            answer = result.get("answer") or ""
            for start in range(0, len(answer), 24):
                yield _sse("answer", {"delta": answer[start : start + 24]})
            yield _sse(
                "done",
                {
                    "trace_id": trace_id,
                    "route": result.get("route"),
                    "citations": result.get("citations", []),
                },
            )
        except Violation as exc:
            audit(ledger, trace_id, "chat", "blocked", exc.code)
            yield _sse("error", {"message": exc.message, "trace_id": trace_id})
            yield _sse("done", {"trace_id": trace_id, "route": "blocked"})
        except Exception:
            audit(ledger, trace_id, "chat", "error", "CHAT_ERROR")
            yield _sse("error", {"message": "问答失败，请稍后重试", "trace_id": trace_id})
            yield _sse("done", {"trace_id": trace_id, "route": "error"})

    return StreamingResponse(event_stream(), media_type="text/event-stream")


# ---------- /eval/run ----------
class EvalRequest(BaseModel):
    cases_path: str
    prompt_version: str | None = None
    thresholds: dict[str, float] | None = None


@app.post("/eval/run")
def eval_run(request: Request, req: EvalRequest):
    trace_id = generate_trace_id()
    request.state.trace_id = trace_id
    config = make_config()
    config.trace_id = trace_id
    ledger = Ledger(config.sqlite_path)
    try:
        if req.prompt_version:
            validate_id(req.prompt_version)
            config.prompt_version = req.prompt_version
        limits = thresholds_for(req.thresholds)
        cases = load_cases(case_file(req.cases_path, EVAL_DIR), config)
        if not 1 <= len(cases) <= 200:
            raise Violation("CASE_COUNT", "用例条数须在 1~200 之间", 422)
        for case in cases:
            if not case.question or len(case.question) > 4000:
                raise Violation("QUESTION_LENGTH", "请检查用例问题长度", 422)
            check_text(case.case_id + " " + case.category)
        graph = build_graph(make_llm(config), config, retriever=make_retriever())

        def entry(question: str, case_config: RunConfig) -> RunResult:
            case_trace = case_config.trace_id or generate_trace_id()
            try:
                check_text(question)
            except Violation as exc:
                audit(ledger, trace_id, "evaluate", "blocked", exc.code)
                return RunResult(
                    answer=None, docs=[], prompt_id=case_config.prompt_version, trace_id=case_trace
                )
            try:
                result = graph.invoke(
                    initial_state(question, trace_id=case_trace),
                    graph_config(case_trace),
                )
            except Violation as exc:
                audit(ledger, trace_id, "evaluate", "blocked", exc.code)
                raise
            result = _protect_result(result, ledger, trace_id, "evaluate")
            docs = [
                RetrievalResult(**doc) for doc in result.get("docs", []) if isinstance(doc, dict)
            ]
            return RunResult(
                answer=None
                if any(item["node"] == "fallback" for item in result.get("history", []))
                else result.get("answer"),
                citations=result.get("citations") or [],
                docs=docs,
                prompt_id=case_config.prompt_version,
                trace_id=case_trace,
            )

        runs = run_cases(cases, entry, config)
        metrics = compute_metrics(runs, cases)

        version = active_version(config)
        report_path = Path("data/reports") / f"eval_{trace_id}.md"
        write_report(
            metrics,
            cases,
            runs,
            config,
            report_path,
            index_version=version,
        )
        values = metrics_to_dict(metrics)
        gate = record_run(ledger, trace_id, values, limits, runs, version)
        audit(ledger, trace_id, "evaluate", "allowed", "RUN_COMPLETED")
    except Violation as exc:
        return _deny(ledger, trace_id, "evaluate", exc)
    except AgentKitError:
        audit(ledger, trace_id, "evaluate", "error", "EVAL_FAILED")
        return _error(422, "用例格式或评测配置错误", trace_id)
    except Exception:
        audit(ledger, trace_id, "evaluate", "error", "EVAL_ERROR")
        return _error(500, "评测执行失败，请稍后重试", trace_id)

    return {
        "trace_id": trace_id,
        "report_path": str(report_path),
        "gate_passed": gate.passed,
        "failures": gate.failures,
        "metrics": values,
    }
