"""AR 浏览器原型入口。媒体文件保留在终端，服务端只处理用户选择的静帧。"""

from __future__ import annotations

from collections.abc import Callable
from pathlib import Path
from typing import Annotated, Literal

from fastapi import FastAPI, Form, Request, UploadFile
from fastapi.concurrency import run_in_threadpool
from fastapi.responses import HTMLResponse, JSONResponse
from pydantic import BaseModel, Field

from agentkit.common.platform import Ledger
from agentkit.common.trace import generate_trace_id
from agentkit.media import IMAGE_TYPES, inspect_image
from agentkit.risk_platform import Violation, audit, fingerprint, read_upload, validate_id
from app.field import Check, Registry, candidates, compare, find_passages, registry_from_env


class Receipt(BaseModel):
    kind: Literal["photo", "video"]
    sha256: str = Field(pattern="^[a-f0-9]{64}$")
    size: int = Field(gt=0, le=128 * 1024 * 1024)


def mount_field(
    app: FastAPI, ledger_factory: Callable[[], Ledger], registry: Registry | None = None
):
    registry = registry or registry_from_env()

    @app.middleware("http")
    async def field_access(request: Request, call_next):
        if request.url.path.startswith("/field/"):
            origin = request.headers.get("origin")
            if (
                request.url.hostname not in {"127.0.0.1", "localhost", "::1", "testserver"}
                or not request.client
                or request.client.host not in {"127.0.0.1", "::1", "testclient"}
                or (origin and origin != str(request.base_url).rstrip("/"))
            ):
                return JSONResponse({"error": {"message": "仅限本机同源核验"}}, status_code=403)
        return await call_next(request)

    @app.get("/field/status", tags=["现场核验"])
    def status():
        return {"source": registry.source, "mode": "manual_confirmation"}

    @app.get("/", response_class=HTMLResponse, include_in_schema=False)
    def field():
        return HTMLResponse(
            Path(__file__).with_name("index.html").read_text(encoding="utf-8"),
            headers={
                "Cache-Control": "no-store",
                "Permissions-Policy": "camera=(self), microphone=(self)",
                "Content-Security-Policy": "default-src 'self'; script-src 'unsafe-inline'; style-src 'unsafe-inline'; img-src 'self' blob:; media-src blob:; frame-ancestors 'none'; base-uri 'none'",
            },
        )

    @app.exception_handler(Violation)
    async def blocked(request: Request, exc: Violation):
        trace = generate_trace_id()
        audit(ledger_factory(), trace, "field", "blocked", exc.code)
        return JSONResponse(
            {"error": {"message": exc.message, "code": exc.code, "trace_id": trace}},
            status_code=exc.status,
        )

    @app.post("/field/scan", tags=["现场记录"])
    async def scan(file: UploadFile, use_vision: Annotated[bool, Form()] = False):
        suffix, content = await read_upload(file, IMAGE_TYPES)
        trace = generate_trace_id()
        image = await run_in_threadpool(
            inspect_image, content, suffix, "文档或现场图片版面", use_vision
        )
        hits = candidates(image)
        ledger = ledger_factory()
        ledger.record(
            "data", trace, "field_scan", "review", candidates=len(hits), **image.summary()
        )
        audit(ledger, trace, "field_scan", "review", "CHECK_ORIGINAL")
        return JSONResponse(
            {
                "trace_id": trace,
                "candidates": hits,
                "layout": image.layout.model_dump() if image.layout else None,
                **image.summary(),
            },
            headers={"Cache-Control": "no-store"},
        )

    @app.post("/field/check", tags=["现场核验"])
    def check(req: Check):
        if req.capture_id is not None:
            validate_id(req.capture_id)
            if not any(
                row["operation"] == "field_scan"
                for row in ledger_factory().overview(1, req.capture_id)["data"]["recent"]
            ):
                raise Violation("UNKNOWN_CAPTURE", "没有对应的采集记录", 422)
        trace = req.capture_id or generate_trace_id()
        verdict = compare(req, registry)
        ledger = ledger_factory()
        ledger.record(
            "risk",
            trace,
            "check_" + req.kind,
            "review" if verdict["status"] == "pending_review" else "no_match",
            code=verdict["status"],
            source=registry.source,
        )
        return {"trace_id": trace, **verdict}

    @app.post("/field/reference", tags=["规范查阅"])
    async def reference(file: UploadFile, keywords: Annotated[str, Form(max_length=300)]):
        suffix, content = await read_upload(file, {".pdf", ".docx"})
        trace = generate_trace_id()
        matches = await run_in_threadpool(find_passages, content, suffix, keywords, trace)
        ledger = ledger_factory()
        ledger.record(
            "data",
            trace,
            "reference",
            "found" if matches else "no_match",
            sha256=fingerprint(content),
            size=len(content),
            matches=len(matches),
        )
        audit(ledger, trace, "reference", "allowed", "LOCAL_SEARCH")
        return JSONResponse(
            {"trace_id": trace, "matches": matches}, headers={"Cache-Control": "no-store"}
        )

    @app.post("/field/receipts", tags=["现场记录"])
    def receipt(item: Receipt):
        trace = generate_trace_id()
        ledger_factory().record(
            "data", trace, "local_" + item.kind, "declared", sha256=item.sha256, size=item.size
        )
        return {"trace_id": trace, "source": "client_declared", "server_stored_media": False}
