"""Bounded process-local cache of verified answers. Never store queries or original files."""

from __future__ import annotations

import hashlib
import json
import threading
import time
from collections import OrderedDict

from agentkit.risk_platform import redact
from app.nodes.common import evidence_for
from app.prompts.loader import PROMPTS_DIR


def cache_key(config, state, session):
    docs = state.get("docs") or []
    if (
        not config.local_retrieval
        or not config.structured_output
        or not config.retrieval_first
        or not docs
        or config.temperature != 0
        or state.get("risk") != "normal"
        or state.get("intent", {}).get("intent") != "query"
        or not all(d.get("metadata", {}).get("index_version") for d in docs)
    ):
        return None
    payload = [
        config.as_env_dict(),
        session,
        state.get("tenant"),
        state.get("question"),
        state.get("query_parts"),
        [(d["doc_id"], d["content"], d["metadata"]) for d in docs],
    ]
    digest = hashlib.sha256(json.dumps(payload, sort_keys=True, ensure_ascii=False).encode())
    for path in sorted(PROMPTS_DIR.glob("*.md")):
        digest.update(path.name.encode())
        digest.update(path.read_bytes())
    return digest.digest()


class VerifiedAnswers:
    def __init__(self, limit=64, ttl=300):
        self._items = OrderedDict()
        self._limit = limit
        self._ttl = ttl
        self._lock = threading.Lock()

    def discard(self, key):
        with self._lock:
            self._items.pop(key, None)

    def get(self, key):
        with self._lock:
            now = time.monotonic()
            for expired in [k for k, v in self._items.items() if v[0] <= now]:
                del self._items[expired]
            if key not in self._items:
                return None
            self._items.move_to_end(key)
            _, answer, refs = self._items[key]
            return {
                "answer": answer,
                "citations": list(refs),
                "route": "done",
                "verify_passed": True,
            }

    def put(self, key, result):
        answer = result.get("answer")
        refs = result.get("citations") or []
        if (
            not key
            or not answer
            or result.get("route") != "done"
            or not result.get("verify_passed")
            or result.get("degraded")
            or not evidence_for(result.get("docs", []), refs)
            or result.get("risk") != "normal"
            or redact(answer) != answer
        ):
            return
        with self._lock:
            self._items[key] = (time.monotonic() + self._ttl, answer, tuple(refs))
            self._items.move_to_end(key)
            while len(self._items) > self._limit:
                self._items.popitem(last=False)
