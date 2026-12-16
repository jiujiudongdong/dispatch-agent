"""公共模块：配置、结果、追踪、数据库封装。"""
from .config import RunConfig
from .result import RunResult, RetrievalResult
from .trace import TraceLogger, generate_trace_id
from .db import get_db

__all__ = [
    "RunConfig",
    "RunResult",
    "RetrievalResult",
    "TraceLogger",
    "generate_trace_id",
    "get_db",
]
