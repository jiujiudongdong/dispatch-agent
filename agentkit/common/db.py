"""Lightweight local SQLite wrapper."""

from __future__ import annotations

import os
import sqlite3
from contextlib import contextmanager
from pathlib import Path
from typing import Iterator, Optional


def _resolve_path(path: str) -> str:
    """Resolve relative paths against project root."""
    p = Path(path)
    if not p.is_absolute():
        project_root = Path(__file__).resolve().parent.parent.parent
        p = project_root / p
    p.parent.mkdir(parents=True, exist_ok=True)
    return str(p)


@contextmanager
def get_db(path: Optional[str] = None) -> Iterator[sqlite3.Connection]:
    """Context manager yielding a sqlite3.Connection with auto commit/rollback/close."""
    if path is None:
        path = os.environ.get("SQLITE_PATH", "data/app.db")
    resolved = _resolve_path(path)
    conn = sqlite3.connect(resolved)
    conn.row_factory = sqlite3.Row
    conn.execute("PRAGMA journal_mode = WAL;")
    conn.execute("PRAGMA foreign_keys = ON;")
    try:
        yield conn
        conn.commit()
    except Exception:
        conn.rollback()
        raise
    finally:
        conn.close()
