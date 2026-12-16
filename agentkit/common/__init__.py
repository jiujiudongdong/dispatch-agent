"""Common module: config, result, trace, db, errors."""

from .config import RunConfig
from .db import get_db
from .errors import (
    AgentKitError,
    ChunkError,
    IndexBuildError,
    ParseError,
    QualityError,
    RetrievalError,
    TagError,
    VersionError,
)
from .result import RetrievalResult, RunResult
from .trace import TraceLogger, generate_trace_id

__all__ = [
    "RunConfig",
    "RunResult",
    "RetrievalResult",
    "TraceLogger",
    "generate_trace_id",
    "get_db",
    "AgentKitError",
    "ChunkError",
    "IndexBuildError",
    "ParseError",
    "QualityError",
    "RetrievalError",
    "TagError",
    "VersionError",
]
