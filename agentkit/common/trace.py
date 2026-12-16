"""
结构化日志与 trace_id。

每条日志输出为一行 JSON，字段固定：
  - trace_id : 请求级关联 ID
  - node     : 当前节点名（可为空）
  - level    : DEBUG / INFO / WARNING / ERROR
  - message  : 可读消息
  - elapsed_ms : 自 TraceLogger 构造以来的毫秒数
  - extra    : 任意附加键值对

生产环境可直接替换为 OpenTelemetry / LangSmith，对外接口不变。
"""

from __future__ import annotations

import json
import time
import uuid
from typing import Any, Optional, TextIO


def generate_trace_id() -> str:
    """生成一个 trace_id（使用 UUID4）。"""
    return uuid.uuid4().hex


class TraceLogger:
    """带 trace_id、node、elapsed_ms 的结构化日志器。

    默认写入 stdout，也可以通过 output 参数注入自定义 IO（便于测试）。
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
        self._output = output  # None 时用 print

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
        """派生一个子节点 logger，共享同一 trace_id。"""
        return TraceLogger(trace_id=self.trace_id, node=node, output=self._output)
