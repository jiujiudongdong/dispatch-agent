"""FastAPI 入口：/ingest 入库、/chat SSE 问答、/eval/run 评测。

统一错误结构：{"error": {"message": str, "trace_id": str}}。
异常一律转人话，禁止透传 500 堆栈；每接口记录 trace_id（可透传，缺省自动生成）。
"""

from __future__ import annotations

import asyncio
import json
import os
import uuid
from contextlib import asynccontextmanager
from pathlib import Path
from typing import Literal

from fastapi import FastAPI, File, Form, Request, UploadFile
from fastapi.responses import FileResponse, JSONResponse, StreamingResponse
from fastapi.staticfiles import StaticFiles
from pydantic import BaseModel
from qdrant_client import QdrantClient
from starlette.concurrency import run_in_threadpool

from agentkit.common.config import RunConfig
from agentkit.common.errors import AgentKitError, VersionError
from agentkit.common.platform import Ledger
from agentkit.common.result import RetrievalResult, RunResult
from agentkit.common.trace import generate_trace_id
from agentkit.data_platform import local_search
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
from app.answer_cache import VerifiedAnswers, cache_key
from app.field import check_question, guide_answer
from app.graph.agent_state import initial_state
from app.graph.builder import build_graph, graph_config
from app.llm import OllamaLLM
from app.nodes.common import evidence_for


def warm_retrieval(config):
    """Warm a local index and both local model caches; never generate text or ingest files."""
    try:
        if not active_version(config):
            return "no_index"
        if not local_search.snapshot(config, "default"):
            return "unavailable"
        local_search.embed(["文档检索"])
        local_search.rerank("文档检索", ["本机检索预热"])
        return "ready"
    except Exception:
        return "unavailable"


@asynccontextmanager
async def lifespan(application):
    cfg = make_config()
    task = None
    if cfg.local_retrieval and os.getenv("PRELOAD_RETRIEVAL", "").lower() in {"true", "1", "yes"}:
        task = asyncio.create_task(asyncio.to_thread(warm_retrieval, cfg))
    application.state.preload = task
    try:
        yield
    finally:
        if task is not None:
            await task
        application.state.preload = None


app = FastAPI(
    title="Dispatch Agent · AR 现场记录与规范问答", version="0.2.0-alpha.1", lifespan=lifespan
)

_answers = VerifiedAnswers()
_DEMO_DIR = Path(__file__).resolve().parent.parent / "demo"
if _DEMO_DIR.exists():
    app.mount("/demo", StaticFiles(directory=str(_DEMO_DIR), html=True), name="demo")


# ---------- 可替换工厂（测试注入 Fake，生产走真实实现） ----------
def make_config() -> RunConfig:
    return RunConfig()


mount_platform(app, lambda: Ledger(make_config().sqlite_path))
mount_field(app, lambda: Ledger(make_config().sqlite_path))
EVAL_DIR = Path(__file__).resolve().parents[1] / "data" / "eval"


@app.get("/field/example", include_in_schema=False)
def example():
    sample = Path(__file__).resolve().parents[1] / "examples" / "reference.pdf"
    if not sample.is_file():
        return _error(404, "未安装示例文件，请选择自己的 PDF 或 DOCX。", generate_trace_id())
    return FileResponse(sample, filename="reference.pdf")


@app.get("/field/qa-status")
def qa_status():
    """Report configuration and model presence, without loading models or calling remote hosts."""
    from urllib.parse import urlsplit

    import httpx

    cfg = make_config()
    task = getattr(app.state, "preload", None)
    status = {
        "preload": "disabled" if task is None else task.result() if task.done() else "loading",
        "indexed": bool(active_version(cfg)),
        "retrieval": "BGE + BM25" if cfg.local_retrieval else "Ollama embedding",
        "model": cfg.model_name,
        "verifier": cfg.verification_model
        if cfg.structured_output and cfg.verification_model
        else cfg.model_name,
        "structured": cfg.structured_output,
        "vocabulary_profile": cfg.vocabulary_profile if cfg.local_retrieval else None,
        "ranked_excerpts": bool(
            cfg.local_retrieval
            and cfg.structured_output
            and cfg.ranked_excerpts
            and cfg.brief_verification
            and cfg.extractive_first
            and not cfg.quote_selection
        ),
        "extractive_first": bool(
            cfg.local_retrieval
            and cfg.structured_output
            and cfg.batch_generation
            and cfg.compact_refs
            and cfg.extractive_first
            and not cfg.quote_selection
        ),
        "provider": "unchecked",
    }
    try:
        base = urlsplit(cfg.ollama_base_url)
        if (
            base.scheme != "http"
            or base.hostname not in {"localhost", "127.0.0.1", "::1"}
            or base.username is not None
            or base.path.rstrip("/") not in {"", "/v1"}
        ):
            return status
        response = httpx.get(f"http://{base.netloc}/api/tags", timeout=1.5, trust_env=False)
        response.raise_for_status()
        names = {m["name"].removesuffix(":latest") for m in response.json()["models"]}
        required = {status["model"], status["verifier"]}
        if not cfg.local_retrieval:
            required.add(cfg.embedding_model)
        status["missing"] = sorted(m for m in required if m.removesuffix(":latest") not in names)
        status["provider"] = "missing" if status["missing"] else "installed"
    except (httpx.HTTPError, ValueError, KeyError, TypeError, AttributeError):
        status["provider"] = "unavailable"
    return status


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
    return local_search.embed if config.local_retrieval else OllamaEmbedder(config)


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
    return await _ingest(request, [file], tenant)


@app.post("/ingest/batch")
async def ingest_batch(request: Request, files: list[UploadFile], tenant: str = Form("default")):
    return await _ingest(request, files, tenant)


async def _ingest(request, files, tenant):
    trace_id = generate_trace_id()
    request.state.trace_id = trace_id
    config = make_config()
    config.trace_id = trace_id
    ledger = Ledger(config.sqlite_path)
    try:
        validate_id(tenant)
        if not 1 <= len(files) <= 20:
            raise Violation("BATCH_COUNT", "请选择 1 至 20 份资料", 422)
        uploads = []
        names = set()
        total = 0
        for file in files:
            suffix, content = await read_upload(file, {".pdf", ".docx"})
            total += len(content)
            if total > 50 * 1024 * 1024:
                raise Violation("BATCH_BYTES", "单批文件总量不能超过 50 MiB", 413)
            name = Path((file.filename or "").replace(chr(92), "/")).name
            check_text(name)
            stem = Path(name).stem.casefold()
            if stem in names:
                raise Violation("DUPLICATE", "同一批文件的主文件名不能重复", 422)
            names.add(stem)
            uploads.append((name, suffix, content))
        return await run_in_threadpool(_index_batch, uploads, tenant, config, ledger)
    except Violation as exc:
        return _deny(ledger, trace_id, "ingest", exc)
    except AgentKitError:
        audit(ledger, trace_id, "ingest", "error", "INGEST_FAILED")
        return _error(422, "文档解析或建索引失败", trace_id)
    except Exception:
        audit(ledger, trace_id, "ingest", "error", "INGEST_ERROR")
        return _error(500, "入库失败，请检查模型及运行环境", trace_id)


def _index_batch(uploads, tenant, config, ledger):
    trace_id = config.trace_id
    prepared = []
    count = 0
    for name, suffix, content in uploads:
        check_document(content, suffix)
        doc = parse_document(name, config, content=content)
        check_parsed(doc)
        chunks = chunk_document(doc, config)
        if not chunks:
            raise Violation("EMPTY_DOCUMENT", "未检测到可索引内容", 422)
        count += sum(c.parent_id is not None or ":t" in c.chunk_id for c in chunks)
        if config.local_retrieval and count > local_search.MAX_CHUNKS:
            raise Violation("SNAPSHOT_LIMIT", "本地检索最多支持 5000 个分块，请缩小文档集", 422)
        prepared.append((content, score_chunks(chunks, config), tag_chunks(chunks, config)))
    with local_search.INDEX_LOCK:
        version = generate_version()
        try:
            register_version(version, config)
        except VersionError:
            version = f"{version}_{uuid.uuid4().hex[:8]}"
            register_version(version, config)
        client = make_qdrant(config)
        results = []
        try:
            embedder = make_embedder(config)
            options = {"collection_name": local_search.COLLECTION} if config.local_retrieval else {}
            for _, _, tagged in prepared:
                stats = build_index(
                    tagged,
                    config,
                    version,
                    tenant=tenant,
                    embedder=embedder,
                    client=client,
                    **options,
                )
                if not stats.indexed:
                    raise Violation("EMPTY_INDEX", "未生成可用索引，保留原版本", 422)
                results.append(stats)
        finally:
            client.close()
        reports = [
            record_document(ledger, trace_id, version, content, scores, stats.indexed)
            for (content, scores, _), stats in zip(prepared, results, strict=True)
        ]
        activate_version(version, config)
    audit(ledger, trace_id, "ingest", "allowed", "OK")
    return {
        "trace_id": trace_id,
        "index_version": version,
        "documents": len(results),
        "chunks": sum(r.indexed for r in results),
        "skipped_parents": sum(r.skipped for r in results),
        "rejected": sum(r["rejected"] for r in reports),
        "quality": round(sum(r["quality"] for r in reports) / len(reports), 1),
    }


# ---------- /chat ----------
class ChatRequest(BaseModel):
    question: str
    mode: Literal["chat", "search"] = "chat"
    refresh: bool = False
    summary_only: bool = False
    session_id: str = "default"
    trace_id: str | None = None


def _sse(event: str, payload: dict) -> str:
    return f"event: {event}\ndata: {json.dumps(payload, ensure_ascii=False)}\n\n"


def _steps(retriever):
    if not isinstance(retriever, local_search.LocalSearch):
        return {}
    return {
        "parts": redact(retriever.parts),
        "missing": retriever.missing,
        "retrieval_steps": retriever.events,
    }


@app.post("/chat")
def chat(request: Request, req: ChatRequest):
    config = make_config()
    if req.summary_only:
        config.extractive_first = False
        config.quote_selection = False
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
            local = guide_answer(req.question) if req.mode == "chat" else None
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
            if retriever is None and config.local_retrieval:
                retriever = local_search.LocalSearch()
            if req.mode == "search":
                from agentkit.data_platform.retriever import retrieve
                from app.nodes.common import docs_to_state

                docs = docs_to_state(
                    (retriever or retrieve)(req.question, config, tenant="default")
                )
                for doc in docs:
                    check_text(doc["content"])
                evidence = evidence_for(docs, [f"[{n}]" for n in range(1, min(len(docs), 5) + 1)])
                audit(
                    ledger, trace_id, "chat", "allowed" if docs else "no_match", "EVIDENCE_SEARCH"
                )
                yield _sse(
                    "answer",
                    {
                        "delta": "以下为候选原文，请核对上下文。"
                        if evidence
                        else "资料不足，暂不提供结论。"
                    },
                )
                yield _sse(
                    "done",
                    redact(
                        {
                            "trace_id": trace_id,
                            "route": "search" if evidence else "no_match",
                            "evidence": evidence,
                            **_steps(retriever),
                        }
                    ),
                )
                return
            llm = make_llm(config)
            graph = build_graph(llm, config, retriever=retriever)
            emitted = 0
            evidence_sent = False
            key = None
            reused = False
            result = {}
            # Stream progress only. Unverified intermediate answers stay on the server.
            for state in graph.stream(
                initial_state(req.question, trace_id=trace_id),
                graph_config(req.session_id),
                stream_mode="values",
            ):
                result = state
                history = state.get("history", [])
                for item in history[emitted:]:
                    yield _sse("node", {"node": item["node"], "elapsed_ms": item["elapsed_ms"]})
                emitted = len(history)
                if (
                    not evidence_sent
                    and state.get("docs")
                    and state.get("risk") == "normal"
                    and any(h["node"] == "intent" for h in history)
                ):
                    preview = evidence_for(
                        state["docs"], [f"[{n}]" for n in range(1, min(len(state["docs"]), 5) + 1)]
                    )
                    if preview:
                        yield _sse(
                            "evidence",
                            redact(
                                {
                                    "trace_id": trace_id,
                                    "evidence": preview,
                                    "status": "candidates",
                                    "route": "pending_verification",
                                    **_steps(retriever),
                                }
                            ),
                        )
                        evidence_sent = True
                        if os.getenv("VERIFIED_CACHE", "").lower() in {"true", "1", "yes"}:
                            key = cache_key(config, state, req.session_id)
                            if req.refresh and key:
                                _answers.discard(key)
                            cached = _answers.get(key) if key and not req.refresh else None
                            if cached:
                                result = state | cached
                                reused = True
                                break
            if key and not reused:
                _answers.put(key, result)
            result = _protect_result(result, ledger, trace_id, "chat")
            from app.telemetry import model_summary

            telemetry = model_summary(llm)
            if telemetry["available"]:
                ledger.record(
                    "data",
                    trace_id,
                    "qa_performance",
                    result.get("route") or "unknown",
                    cached=reused,
                    model_ms=telemetry["model_ms"],
                    prompt_tokens=telemetry["prompt_tokens"],
                    completion_tokens=telemetry["completion_tokens"],
                    load_ms=telemetry["load_ms"],
                )
            answer = result.get("answer") or ""
            docs = result.get("docs") or []
            issue = ""
            evidence_labels = result.get("citations") or []
            if docs and (
                result.get("degraded")
                or any(h["node"] == "fallback" for h in result.get("history", []))
            ):
                answer = "生成或引用核验未通过。以下仅展示候选原文，请人工核对。"
                result["route"] = "evidence_only"
                # Candidate passages are not verified citations.
                evidence_labels = [f"[{n}]" for n in range(1, min(len(docs), 5) + 1)]
                result["citations"] = []
                issue = next(
                    (h["issue"] for h in reversed(result["history"]) if h.get("issue")),
                    "verification_failed",
                )
                answer += {
                    "invalid_citations": "模型引用缺失、编号无效或未覆盖全部问题。可分开提问或检查结构化输出设置。",
                    "abstained": "模型未从资料中找到足够依据，请补充资料或限定问题。",
                    "model_error": "模型调用失败或输出被截断，请检查服务状态与模型配置。",
                    "invalid_response": "模型返回格式不完整，请检查结构化输出设置。",
                    "verification_failed": "回答未通过原文核对，请检查问题中的条件或版本。",
                }[issue]
            if not docs and any(
                h.get("issue") == "retrieval_error" for h in result.get("history", [])
            ):
                result["route"] = "error"
                issue = "retrieval_error"
                answer = "检索未能完成，请检查索引、向量模型与重排模型配置。"
            elif not docs and result.get("route") == "done":
                result["route"] = "no_match"
                answer = "资料不足，暂不提供结论。请补充资料或联系人工核对。"
            for start in range(0, len(answer), 24):
                yield _sse("answer", {"delta": answer[start : start + 24]})
            yield _sse(
                "done",
                {
                    "trace_id": trace_id,
                    "route": result.get("route"),
                    "generation": telemetry,
                    "cached": reused,
                    **({"issue": issue} if issue else {}),
                    "citations": result.get("citations", []),
                    "evidence": redact(evidence_for(result.get("docs") or [], evidence_labels)),
                    **(_steps(retriever) if result.get("route") != "pending_review" else {}),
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
        retriever = make_retriever()
        if retriever is None and config.local_retrieval:
            retriever = local_search.LocalSearch()
        llm = make_llm(config)
        graph = build_graph(llm, config, retriever=retriever)
        provider_runs = []

        def entry(question: str, case_config: RunConfig) -> RunResult:
            case_trace = case_config.trace_id or generate_trace_id()
            if hasattr(llm, "calls"):
                llm.calls.clear()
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
            from app.telemetry import model_summary

            provider_runs.append({"trace_id": case_trace, **model_summary(llm)})
            docs = [
                RetrievalResult(**doc) for doc in result.get("docs", []) if isinstance(doc, dict)
            ]
            return RunResult(
                answer=None
                if result.get("degraded")
                or any(item["node"] == "fallback" for item in result.get("history", []))
                else result.get("answer"),
                citations=result.get("citations") or [],
                token_usage={
                    key: sum(
                        h.get("token_usage", {}).get(key, 0) for h in result.get("history", [])
                    )
                    for key in ("prompt", "completion")
                },
                docs=docs,
                prompt_id=case_config.prompt_version,
                trace_id=case_trace,
            )

        runs = run_cases(cases, entry, config)
        metrics = compute_metrics(runs, cases)
        from agentkit.eval_platform.evidence_report import evidence_summary

        evidence_metrics = evidence_summary(metrics)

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
        report_path.with_suffix(".json").write_text(
            json.dumps(
                {
                    "trace_id": trace_id,
                    "index_version": version,
                    "metrics": metrics_to_dict(metrics),
                    "evidence": evidence_metrics,
                    "estimated_tokens": {
                        k: sum((r.result.token_usage or {}).get(k, 0) for r in runs if r.result)
                        for k in ("prompt", "completion")
                    },
                    "provider_usage": provider_runs,
                    "token_accounting": "character/word estimates from node history, not billed tokens",
                    "thresholds": limits,
                    "gate_passed": gate.passed,
                    "failures": gate.failures,
                },
                ensure_ascii=False,
                indent=2,
            ),
            encoding="utf8",
        )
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
        "evidence_metrics": evidence_metrics,
    }
