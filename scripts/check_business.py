"""Run an isolated, source-pinned support-document retrieval evaluation."""

from __future__ import annotations

import argparse
import hashlib
import io
import json
import os
import re
import statistics
import tempfile
import time
from pathlib import Path
from unittest.mock import patch

BASE = Path(__file__).resolve().parents[1]
PACK = BASE / "docs/business"
SOURCES = json.loads((PACK / "sources.json").read_text(encoding="utf8"))
URL = (
    "https://raw.githubusercontent.com/kubernetes/website/"
    + SOURCES["commit"]
    + "/content/zh-cn/docs/concepts/"
)


def checked(raw, meta):
    if hashlib.sha256(raw).hexdigest() != meta["sha256"]:
        raise ValueError("Source digest mismatch: " + meta["path"])
    return raw.decode("utf8")


def load_source(cache, key, offline):
    meta = SOURCES["files"][key]
    path = cache / (key + ".md")
    if path.exists():
        return checked(path.read_bytes(), meta)
    if offline:
        raise FileNotFoundError(path)
    import requests

    result = requests.get(URL + meta["path"], timeout=45)
    result.raise_for_status()
    body = checked(result.content, meta)
    cache.mkdir(exist_ok=True, parents=True)
    path.write_bytes(result.content)
    return body


def sections(markdown):
    """Extract the translated prose, never interpreting Hugo directives or commands."""
    text = markdown.replace("\r\n", "\n")
    text = re.sub(r"^---\n.*?\n---\n", "", text, flags=re.S)
    text = re.sub(r"<!--.*?-->", "", text, flags=re.S)
    text = re.sub(r"^\s*~~~.*?^\s*~~~[ \t]*$|^\s*```.*?^\s*```[ \t]*$", "", text, flags=re.M | re.S)
    text = re.sub(r"{{[<%].*?[>%]}}", "", text, flags=re.S)
    text = re.sub(r"\[([^\]]+)\]\([^)]*\)", r"\1", text)
    for line in text.splitlines():
        line = re.sub(r"{#[^}]+}", "", line.strip())
        line = re.sub(r"[`*]", "", line).strip()
        if not line or line.startswith(("|", "<", "![")) or "://" in line:
            continue
        heading = line.startswith("#")
        line = re.sub(r"^(?:#+|[-+>])\s*", "", line).strip()
        if line and (heading or re.search(r"[\u4e00-\u9fff]", line)):
            yield heading, line


def office(markdown):
    from docx import Document

    doc = Document()
    for heading, line in sections(markdown):
        if heading:
            doc.add_heading(line, level=1)
        else:
            doc.add_paragraph(line)
    buf = io.BytesIO()
    doc.save(buf)
    return buf.getvalue()


def match(item, expected):
    def compact(s):
        return "".join(s.casefold().split())

    # The batch API rejects duplicate stems across extensions.
    return Path(item["file"]).stem == expected["source"] and all(
        compact(t) in compact(item["text"]) for t in expected["contains"]
    )


def score(case, done, elapsed_ms):
    hits = done["evidence"][:5]
    targets = case["expected"]
    # A target represents the answer-bearing text, not the filename alone.
    if len({t["source"] for t in targets}) != len(targets):
        raise ValueError("Cross-file targets must be distinct")
    positions = []
    assigned = []
    for n, t in enumerate(targets, 1):
        matched = [(rank, e) for rank, e in enumerate(hits, 1) if match(e, t)]
        positions.append(matched[0][0] if matched else None)
        assigned.append(next((rank for rank, e in matched if n in e["parts"]), None))
    return {
        "id": case["id"],
        "ms": elapsed_ms,
        "expected": len(targets),
        "route": done["route"],
        "hit_ranks": positions,
        "assigned_ranks": assigned,
        "retrieved": [e["chunk"] for e in hits],
    }


def summary(rows):
    positives = [r for r in rows if r["expected"]]
    cross = [r for r in positives if r["expected"] > 1]
    negative = [r for r in rows if not r["expected"]]
    return {
        "questions": len(rows),
        "targets": sum(r["expected"] for r in positives),
        "hits_at_5": sum(bool(rank) for r in positives for rank in r["hit_ranks"]),
        "cross_questions": len(cross),
        "cross_targets": sum(r["expected"] for r in cross),
        "cross_hits_at_5": sum(bool(rank) for r in cross for rank in r["hit_ranks"]),
        "cross_complete": sum(all(r["hit_ranks"]) for r in cross),
        "cross_assigned_complete": sum(all(r["assigned_ranks"]) for r in cross),
        "negative": len(negative),
        "negative_rejected": sum(r["route"] == "no_match" and not r["retrieved"] for r in negative),
        "median_search_ms": statistics.median(r["ms"] for r in rows),
    }


def search_result(stream: str) -> dict:
    """Read the final event, preserving literal 'data: ' inside document passages."""
    lines = stream.rstrip().replace("\r\n", "\n").rsplit("\n", 2)
    if len(lines) < 2 or lines[-2] != "event: done" or not lines[-1].startswith("data: "):
        raise RuntimeError("No final search event")
    return json.loads(lines[-1].removeprefix("data: "))


def evaluate(cache, offline):
    questions = (PACK / "cases.json").read_bytes().replace(b"\r\n", b"\n")
    cases = json.loads(questions)
    uploads = [
        ("files", (key + ".docx", office(load_source(cache, key, offline))))
        for key in SOURCES["files"]
    ]
    report = run_search(uploads, cases)
    return {
        **report,
        "source_commit": SOURCES["commit"],
        "cases_sha256": hashlib.sha256(questions).hexdigest(),
    }


def run_search(uploads, cases, *, verbose=True):
    """Run in a temporary index. Only validated public inputs are printed."""
    with (
        tempfile.TemporaryDirectory(prefix="ops-retrieval-") as temp,
        patch.dict(
            os.environ,
            {
                "SQLITE_PATH": str(Path(temp) / "ops.sqlite"),
                "QDRANT_PATH": str(Path(temp) / "qdrant"),
                "FIELD_REGISTRY_FILE": "",
                "LOCAL_RETRIEVAL": "true",
                "VOCABULARY_PROFILE": "auto",
                "PRELOAD_RETRIEVAL": "false",
                "EMBED_BATCH_SIZE": "32",
                "HF_HUB_OFFLINE": "1",
                "TOP_K": "5",
                "THRESHOLD": "0.5",
                "CHILD_CHUNK_SIZE": "200",
                "PARENT_CHUNK_SIZE": "800",
                "CHUNK_OVERLAP": "50",
            },
        ),
    ):
        from fastapi.testclient import TestClient

        from agentkit.data_platform.local_search import snapshot
        from api.main import app, make_config

        with TestClient(app, base_url="http://127.0.0.1") as client:
            result = client.post("/ingest/batch", files=uploads)
            if not result.is_success:
                detail = result.text[:220] if verbose else ""
                raise RuntimeError(f"Ingestion failed: {result.status_code} {detail}")
            indexed = result.json()
            config = make_config()
            chunks = snapshot(config, "default")[0]
            for c in cases:
                for t in c["expected"]:
                    if not any(match(chunk, t) for chunk in chunks):
                        source = t["source"] if verbose else ""
                        raise ValueError(f"No indexed passage matches {c['id']} {source}")
            rows = []
            for case in cases:
                start = time.perf_counter()
                response = client.post(
                    "/chat", json={"mode": "search", "question": case["question"]}
                )
                response.raise_for_status()
                done = search_result(response.text)
                if done["route"] not in {"search", "no_match"} or not done.get("retrieval_steps"):
                    raise RuntimeError(f"Search failed: {case['id']}")
                row = score(case, done, round((time.perf_counter() - start) * 1000))
                rows.append(row)
                if verbose:
                    print(row["id"], row["hit_ranks"], row["assigned_ranks"], row["ms"], flush=True)
    return {
        "documents": indexed["documents"],
        "chunks": len(chunks),
        "metrics": summary(rows),
        "cases": rows,
    }


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--cache", type=Path, default=BASE / "data/reports/business-cache")
    parser.add_argument("--offline", action="store_true")
    parser.add_argument("--output", type=Path, default=BASE / "data/reports/business.json")
    args = parser.parse_args()
    report = evaluate(args.cache, args.offline)
    args.output.parent.mkdir(parents=True, exist_ok=True)
    args.output.write_text(json.dumps(report, ensure_ascii=False, indent=2) + "\n", encoding="utf8")
    print(report["metrics"])


if __name__ == "__main__":
    main()
