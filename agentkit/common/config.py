"""Runtime config: all fields injected via env vars or constructor args."""

from __future__ import annotations

import os
from dataclasses import dataclass, field

try:
    from dotenv import load_dotenv

    load_dotenv()
except ImportError:
    pass


def _env(name: str, default: str | None = None) -> str | None:
    return os.environ.get(name, default)


def _env_int(name: str, default: int) -> int:
    v = os.environ.get(name)
    return int(v) if v is not None else default


def _env_float(name: str, default: float) -> float:
    v = os.environ.get(name)
    return float(v) if v is not None else default


def _env_bool(name: str, default: bool = False) -> bool:
    v = os.environ.get(name)
    if v is None:
        return default
    return v.strip().lower() in ("1", "true", "yes", "on")


@dataclass
class RunConfig:
    """Full config for a retrieval / QA call.

    All fields can be overridden via .env or constructor kwargs.
    """

    # retrieval
    retrieval_first: bool = field(default_factory=lambda: _env_bool("RETRIEVAL_FIRST"))
    vocabulary_profile: str = field(default_factory=lambda: _env("VOCABULARY_PROFILE", "auto"))
    local_retrieval: bool = field(default_factory=lambda: _env_bool("LOCAL_RETRIEVAL"))
    top_k: int = field(default_factory=lambda: _env_int("TOP_K", 5))
    threshold: float = field(default_factory=lambda: _env_float("THRESHOLD", 0.5))

    structured_output: bool = field(default_factory=lambda: _env_bool("STRUCTURED_OUTPUT"))

    verification_model: str | None = field(default_factory=lambda: _env("VERIFY_MODEL_NAME", None))

    # generation
    ranked_excerpts: bool = field(default_factory=lambda: _env_bool("RANKED_EXCERPTS"))
    extractive_first: bool = field(default_factory=lambda: _env_bool("EXTRACTIVE_FIRST"))
    quote_selection: bool = field(default_factory=lambda: _env_bool("EXPERIMENTAL_QUOTE_SELECTION"))
    compact_refs: bool = field(default_factory=lambda: _env_bool("COMPACT_REFS"))
    batch_generation: bool = field(default_factory=lambda: _env_bool("BATCH_GENERATION"))
    brief_verification: bool = field(default_factory=lambda: _env_bool("BRIEF_VERIFICATION"))
    compact_generation: bool = field(default_factory=lambda: _env_bool("COMPACT_GENERATION"))
    temperature: float = field(default_factory=lambda: _env_float("TEMPERATURE", 0.7))
    seed: int = field(default_factory=lambda: _env_int("SEED", 42))

    # model / prompt
    model_name: str = field(default_factory=lambda: _env("MODEL_NAME", "qwen2.5:7b-instruct"))
    prompt_version: str = field(default_factory=lambda: _env("PROMPT_VERSION", "v1"))
    embedding_model: str = field(
        default_factory=lambda: _env("EMBEDDING_MODEL", "nomic-embed-text")
    )
    embed_batch_size: int = field(default_factory=lambda: _env_int("EMBED_BATCH_SIZE", 32))
    llm_timeout_s: float = field(default_factory=lambda: _env_float("LLM_TIMEOUT_S", 60.0))

    # chunking（父块 / 子块 / 子块重叠，单位：token 估算值）
    parent_chunk_size: int = field(default_factory=lambda: _env_int("PARENT_CHUNK_SIZE", 800))
    child_chunk_size: int = field(default_factory=lambda: _env_int("CHILD_CHUNK_SIZE", 200))
    chunk_overlap: int = field(default_factory=lambda: _env_int("CHUNK_OVERLAP", 50))

    # quality（总分低于该值标记 rejected，不阻断入库）
    quality_threshold: int = field(default_factory=lambda: _env_int("QUALITY_THRESHOLD", 60))

    # tracing
    trace_id: str | None = field(default_factory=lambda: _env("TRACE_ID", None))

    # local-lightweight paths (swap for prod services later)
    ollama_base_url: str = field(
        default_factory=lambda: _env("OLLAMA_BASE_URL", "http://localhost:11434/v1")
    )
    qdrant_path: str = field(default_factory=lambda: _env("QDRANT_PATH", "data/qdrant"))
    sqlite_path: str = field(default_factory=lambda: _env("SQLITE_PATH", "data/app.db"))

    def as_env_dict(self) -> dict[str, str]:
        """Export as printable env var dict (no secrets)."""
        return {
            "VOCABULARY_PROFILE": self.vocabulary_profile,
            "LOCAL_RETRIEVAL": str(self.local_retrieval),
            "STRUCTURED_OUTPUT": str(self.structured_output),
            "RETRIEVAL_FIRST": str(self.retrieval_first),
            "COMPACT_GENERATION": str(self.compact_generation),
            "RANKED_EXCERPTS": str(self.ranked_excerpts),
            "EXTRACTIVE_FIRST": str(self.extractive_first),
            "COMPACT_REFS": str(self.compact_refs),
            "EXPERIMENTAL_QUOTE_SELECTION": str(self.quote_selection),
            "BATCH_GENERATION": str(self.batch_generation),
            "BRIEF_VERIFICATION": str(self.brief_verification),
            "VERIFY_MODEL_NAME": self.verification_model or "",
            "TOP_K": str(self.top_k),
            "THRESHOLD": str(self.threshold),
            "TEMPERATURE": str(self.temperature),
            "SEED": str(self.seed),
            "MODEL_NAME": self.model_name,
            "PROMPT_VERSION": self.prompt_version,
            "EMBEDDING_MODEL": self.embedding_model,
            "EMBED_BATCH_SIZE": str(self.embed_batch_size),
            "LLM_TIMEOUT_S": str(self.llm_timeout_s),
            "PARENT_CHUNK_SIZE": str(self.parent_chunk_size),
            "CHILD_CHUNK_SIZE": str(self.child_chunk_size),
            "CHUNK_OVERLAP": str(self.chunk_overlap),
            "QUALITY_THRESHOLD": str(self.quality_threshold),
            "OLLAMA_BASE_URL": self.ollama_base_url,
            "QDRANT_PATH": self.qdrant_path,
            "SQLITE_PATH": self.sqlite_path,
        }
