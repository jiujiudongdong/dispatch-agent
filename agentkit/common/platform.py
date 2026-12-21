"""各中台共用的本地事件账本。只保存选定的结构化摘要。"""

from __future__ import annotations

import json
from typing import Literal

from agentkit.common.db import get_db

Domain = Literal["data", "eval", "risk"]
SCHEMA = """
CREATE TABLE IF NOT EXISTS platform_events (
    id INTEGER PRIMARY KEY, created_at TEXT NOT NULL DEFAULT CURRENT_TIMESTAMP,
    domain TEXT NOT NULL CHECK(domain IN ('data','eval','risk')),
    trace_id TEXT NOT NULL, operation TEXT NOT NULL, outcome TEXT NOT NULL,
    summary TEXT NOT NULL
);
CREATE INDEX IF NOT EXISTS platform_domain ON platform_events(domain,id);
CREATE INDEX IF NOT EXISTS platform_trace ON platform_events(trace_id,id);
"""


class Ledger:
    def __init__(self, path: str | None = None):
        self.path = path
        with get_db(path) as db:
            db.executescript(SCHEMA)

    def record(self, domain: Domain, trace: str, operation: str, outcome: str, **summary) -> None:
        with get_db(self.path) as db:
            db.execute(
                "INSERT INTO platform_events(domain,trace_id,operation,outcome,summary) VALUES(?,?,?,?,?)",
                (domain, trace, operation, outcome, json.dumps(summary, allow_nan=False)),
            )

    def overview(self, limit: int = 10, trace: str | None = None) -> dict:
        where = "domain=?" + (" AND trace_id=?" if trace else "")
        result = {}
        with get_db(self.path) as db:
            for domain in ("data", "eval", "risk"):
                params = (domain, trace) if trace else (domain,)
                counts = dict(
                    db.execute(
                        f"SELECT outcome,COUNT(*) FROM platform_events WHERE {where} GROUP BY outcome",
                        params,
                    )
                )
                rows = db.execute(
                    f"SELECT * FROM platform_events WHERE {where} ORDER BY id DESC LIMIT ?",
                    (*params, limit),
                )
                result[domain] = {
                    "counts": counts,
                    "total": sum(counts.values()),
                    "recent": [
                        {**dict(row), "summary": json.loads(row["summary"])} for row in rows
                    ],
                }
        return result
