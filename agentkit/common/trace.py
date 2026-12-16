"""Structured JSON-line logging with trace_id generation."""

from __future__ import annotations

import json
import time
import uuid
from typing import Any, Optional, TextIO


def generate_trace_id() -> str:
    """Generate a UUID4 trace_id."""
    return uuid.uuid4().hex


class TraceLogger:
    """Logger that emits one JSON object per line.

    Default output is stdout; pass output=StringIO() for testing.
    """

    def __init__(
        self,
        trace_id: Optional[str] = None,
        node: str = "",
        output: Optional[TextIO] = None,
    ) -> None:
        self.trace_id = trace_id or generate_trace_id()
        self.node = node
        self._start = time.perf_counter()
        self._output = output

    def _emit(self, level: str, message: str, extra: Optional[dict[str, Any]] = None) -> None:
        elapsed_ms = int((time.perf_counter() - self._start) * 1000)
        record: dict[str, Any] = {
            "trace_id": self.trace_id,
            "node": self.node,
            "level": level,
            "message": message,
            "elapsed_ms": elapsed_ms,
            "extra": extra or {},
        }
        line = json.dumps(record, ensure_ascii=False)
        if self._output is not None:
            self._output.write(line + "\n")
        else:
            print(line)

    def debug(self, message: str, **extra: Any) -> None:
        self._emit("DEBUG", message, extra)

    def info(self, message: str, **extra: Any) -> None:
        self._emit("INFO", message, extra)

    def warning(self, message: str, **extra: Any) -> None:
        self._emit("WARNING", message, extra)

    def error(self, message: str, **extra: Any) -> None:
        self._emit("ERROR", message, extra)

    def child(self, node: str) -> "TraceLogger":
        """Create a child node logger sharing the same trace_id."""
        return TraceLogger(trace_id=self.trace_id, node=node, output=self._output)
