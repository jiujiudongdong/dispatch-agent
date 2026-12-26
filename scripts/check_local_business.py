"""Evaluate an explicitly chosen local pack. Do not fetch a corpus or export source names."""

import argparse
import json
from contextlib import redirect_stdout
from os import devnull
from pathlib import Path

from scripts.check_business import BASE, run_search


def load_pack(pack):
    doc_dir = pack / "documents"
    labels = pack / "cases.json"
    if not doc_dir.is_dir() or not labels.is_file() or doc_dir.is_symlink() or labels.is_symlink():
        raise ValueError("Expected a documents directory and cases.json")
    files = sorted(p for p in doc_dir.iterdir() if p.suffix.lower() in {".pdf", ".docx"})
    if not 1 <= len(files) <= 20 or len({p.stem.casefold() for p in files}) != len(files):
        raise ValueError("Provide 1-20 documents with distinct stems")
    if (
        any(p.is_symlink() or not p.is_file() for p in files)
        or sum(p.stat().st_size for p in files) > 50 * 1024 * 1024
    ):
        raise ValueError("Expected regular files within the batch limit")
    cases = json.loads(labels.read_text(encoding="utf-8-sig"))
    if not isinstance(cases, list) or not cases:
        raise ValueError("Expected a nonempty question list")
    names = {p.stem for p in files}
    for n, c in enumerate(cases, 1):
        if (
            not isinstance(c, dict)
            or not isinstance(c.get("question"), str)
            or not c["question"].strip()
            or not isinstance(c.get("expected"), list)
            or len(c["expected"]) > 5
        ):
            raise ValueError(f"Invalid question at row {n}")
        seen = set()
        for target in c["expected"]:
            if (
                not isinstance(target, dict)
                or not isinstance(target.get("source"), str)
                or target["source"] not in names
                or target["source"] in seen
                or not isinstance(target.get("contains"), list)
                or not target["contains"]
                or not all(isinstance(t, str) and t.strip() for t in target["contains"])
            ):
                raise ValueError(f"Invalid evidence label at row {n}")
            seen.add(target["source"])
        c["id"] = n
    return [("files", (p.name, p.read_bytes())) for p in files], cases


def evaluate(pack):
    uploads, cases = load_pack(pack)
    # The ingest trace on stdout can include chunk identifiers and filenames.
    with open(devnull, "w", encoding="utf8") as sink, redirect_stdout(sink):
        report = run_search(uploads, cases, verbose=False)
    return {
        "documents": report["documents"],
        "chunks": report["chunks"],
        "metrics": report["metrics"],
        "cases": [
            {k: row[k] for k in ("id", "expected", "route", "hit_ranks", "assigned_ranks", "ms")}
            for row in report["cases"]
        ],
    }


def main():
    cli = argparse.ArgumentParser()
    cli.add_argument("pack", type=Path, help="Directory containing documents/ and cases.json")
    args = cli.parse_args()
    report = evaluate(args.pack)
    out = BASE / "data/reports/local-business.json"
    out.parent.mkdir(parents=True, exist_ok=True)
    out.write_text(json.dumps(report, indent=2) + "\n", encoding="utf8")
    print(report["metrics"])


if __name__ == "__main__":
    main()
