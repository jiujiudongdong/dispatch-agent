"""SQLite checkpointer：状态落盘，thread_id 用业务会话 ID。

生产替换为 Postgres checkpointer 时保持 make_checkpointer() 接口不变。
"""

from __future__ import annotations

import sqlite3
from pathlib import Path

from agentkit.common.config import RunConfig


def make_checkpointer(config: RunConfig):
    """创建 SQLite checkpointer（自动建表）。"""
    from langgraph.checkpoint.sqlite import SqliteSaver

    path = Path(config.sqlite_path)
    if not path.is_absolute():
        project_root = Path(__file__).resolve().parent.parent.parent
        path = project_root / path
    path.parent.mkdir(parents=True, exist_ok=True)

    conn = sqlite3.connect(str(path), check_same_thread=False)
    saver = SqliteSaver(conn)
    saver.setup()
    return saver
