"""FastAPI 入口：/ingest 入库、/chat SSE 问答、/eval/run 评测。

统一错误结构：{"error": {"message": str, "trace_id": str}}。
异常一律转人话，禁止透传 500 堆栈；每接口记录 trace_id（可透传，缺省自动生成）。
"""

from __future__ import annotations

import json
import uuid
from datetime import datetime
from pathlib import Path

from fastapi import FastAPI, File, Form, Request, UploadFile
from fastapi.responses import JSONResponse, StreamingResponse
from fastapi.staticfiles import StaticFiles
from pydantic import BaseModel
from qdrant_client import QdrantClient

from agentkit.common.config import RunConfig
from agentkit.common.errors import AgentKitError, VersionError
from agentkit.common.result import RetrievalResult, RunResult
from agentkit.common.trace import generate_trace_id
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
from agentkit.eval_platform.gate import check_gate
from agentkit.eval_platform.metrics import compute_metrics, metrics_to_dict
from agentkit.eval_platform.report import write_report
from agentkit.eval_platform.runner import run_cases
from app.graph.agent_state import initial_state
from app.graph.builder import build_graph, graph_config
from app.llm import OllamaLLM

app = FastAPI(title="dispatch-agent spec_qa API")

_DEMO_DIR = Path(__file__).resolve().parent.parent / "demo"
if _DEMO_DIR.exists():
    app.mount("/demo", StaticFiles(directory=str(_DEMO_DIR), html=True), name="demo")


# ---------- 可替换工厂（测试注入 Fake，生产走真实实现） ----------
def make_config() -> RunConfig:
    return RunConfig()


def make_llm(config: RunConfig):
    return OllamaLLM(config)


def make_embedder(config: RunConfig):
    return OllamaEmbedder(config)


def make_qdrant(config: RunConfig) -> QdrantClient:
    return QdrantClient(path=config.qdrant_path)


def make_retriever():
    """返回 None 表示使用数据中台默认 retriever。"""
    return None


def make_upload_dir() -> Path:
    return Path("data/uploads")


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

    suffix = Path(file.filename or "").suffix.lower()
    if suffix not in (".pdf", ".docx"):
        return _error(400, "仅支持 PDF / DOCX 文件", trace_id)

    upload_dir = make_upload_dir()
    upload_dir.mkdir(parents=True, exist_ok=True)
    target = upload_dir / f"{uuid.uuid4().hex}_{Path(file.filename or 'upload').name}"

    try:
        target.write_bytes(await file.read())
        doc = parse_document(target, config)
        chunks = chunk_document(doc, config)
        tagged = tag_chunks(chunks, config)
        rejected = sum(1 for s in score_chunks(chunks, config) if s.rejected)

        version = generate_version()
        try:
            register_version(version, config)
        except VersionError:
            version = f"{version}_{uuid.uuid4().hex[:4]}"
            register_version(version, config)

        stats = build_index(
            tagged,
            config,
            version,
            tenant=tenant,
            embedder=make_embedder(config),
            client=make_qdrant(config),
        )
        activate_version(version, config)
    except AgentKitError as exc:
        return _error(422, exc.message, trace_id)
    except Exception:  # noqa: BLE001 - 转人话，不透传堆栈
        return _error(500, "入库失败，请检查文件或稍后重试", trace_id)

    return {
        "trace_id": trace_id,
        "index_version": version,
        "chunks": stats.indexed,
        "skipped_parents": stats.skipped,
        "rejected": rejected,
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
    trace_id = req.trace_id or generate_trace_id()
    request.state.trace_id = trace_id
    config = make_config()
    config.trace_id = trace_id

    def event_stream():
        try:
            graph = build_graph(
                make_llm(config), config, retriever=make_retriever()
            )
            result = graph.invoke(
                initial_state(req.question, trace_id=trace_id),
                graph_config(req.session_id),
            )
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
        except Exception:  # noqa: BLE001 - 流内异常转为 error 事件，不透传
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
    if req.prompt_version:
        config.prompt_version = req.prompt_version

    try:
        cases = load_cases(req.cases_path, config)
        graph = build_graph(make_llm(config), config, retriever=make_retriever())

        def entry(question: str, case_config: RunConfig) -> RunResult:
            case_trace = case_config.trace_id or generate_trace_id()
            result = graph.invoke(
                initial_state(question, trace_id=case_trace),
                graph_config(case_trace),
            )
            docs = [
                RetrievalResult(**doc) for doc in result.get("docs", []) if isinstance(doc, dict)
            ]
            return RunResult(
                answer=result.get("answer"),
                docs=docs,
                prompt_id=case_config.prompt_version,
                trace_id=case_trace,
            )

        runs = run_cases(cases, entry, config)
        metrics = compute_metrics(runs, cases)

        report_path = Path("data/reports") / f"eval_{datetime.now():%Y%m%d_%H%M%S}.md"
        write_report(
            metrics,
            cases,
            runs,
            config,
            report_path,
            index_version=active_version(config),
        )
        values = metrics_to_dict(metrics)
        gate = check_gate(values, req.thresholds)
    except AgentKitError as exc:
        return _error(422, exc.message, trace_id)
    except Exception:  # noqa: BLE001 - 转人话，不透传堆栈
        return _error(500, "评测执行失败，请稍后重试", trace_id)

    return {
        "trace_id": trace_id,
        "report_path": str(report_path),
        "gate_passed": gate.passed,
        "failures": gate.failures,
        "metrics": values,
    }
