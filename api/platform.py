"""本地只读中台视图，远程读取须设置 PLATFORM_READ_KEY。"""

from __future__ import annotations

import os
import secrets
from collections.abc import Callable
from pathlib import Path

from fastapi import FastAPI, HTTPException, Query, Request
from fastapi.responses import HTMLResponse, Response

from agentkit.common.platform import Ledger


def mount_platform(app: FastAPI, ledger: Callable[[], Ledger]) -> None:
    @app.get("/healthz", include_in_schema=False)
    def health():
        # Liveness only. A ready API does not imply model or OCR availability.
        return {"status": "ok", "service": app.title}

    @app.get("/favicon.ico", include_in_schema=False)
    def icon():
        return Response(
            '<svg xmlns="http://www.w3.org/2000/svg" viewBox="0 0 32 32">'
            '<rect width="32" height="32" rx="7" fill="#126053"/>'
            '<path d="M7 17l6 6 12-14" fill="none" stroke="white" stroke-width="3"/></svg>',
            media_type="image/svg+xml",
        )

    @app.get("/platform", response_class=HTMLResponse, include_in_schema=False)
    def dashboard():
        return Path(__file__).with_name("platform.html").read_text(encoding="utf-8")

    @app.get("/platform/overview", tags=["中台"])
    def overview(
        request: Request,
        limit: int = Query(10, ge=1, le=100),
        trace_id: str | None = Query(None, min_length=1, max_length=64),
    ):
        key = os.environ.get("PLATFORM_READ_KEY")
        if key:
            allowed = secrets.compare_digest(
                request.headers.get("X-Platform-Key", "").encode(), key.encode()
            )
        else:
            allowed = bool(
                request.client
                and request.client.host in {"127.0.0.1", "::1"}
                and request.url.hostname in {"127.0.0.1", "::1", "localhost"}
            )
        if not allowed:
            raise HTTPException(status_code=403, detail="仅允许本机访问或使用已配置的中台读取密钥")
        return {"agent": app.title, **ledger().overview(limit, trace_id)}
