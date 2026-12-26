"""Run real CPU OCR and optional local vision through the application API."""

from __future__ import annotations

import argparse
import json
import os
import time
from pathlib import Path
from tempfile import TemporaryDirectory

from fastapi.testclient import TestClient


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--vision", action="store_true")
    parser.add_argument("--output", type=Path)
    args = parser.parse_args()
    os.environ.setdefault("OCR_ENGINE", "rapidocr")
    with TemporaryDirectory() as temp:
        os.environ["SQLITE_PATH"] = str(Path(temp) / "media.db")
        from api.main import app

        with TestClient(app) as client:
            started = time.perf_counter()
            result = check(client, args.vision)
        result["elapsed_ms"] = round((time.perf_counter() - started) * 1000)
        result["ocr_engine"] = os.environ["OCR_ENGINE"]
        result["vision_enabled"] = args.vision
        result["scope"] = "Fixed synthetic fixtures, not an accuracy estimate"
        text = json.dumps(result, ensure_ascii=False, indent=2)
        print(text)
        if args.output:
            args.output.parent.mkdir(parents=True, exist_ok=True)
            args.output.write_text(text + "\n", encoding="utf8")


def check(client, vision):
    sample = Path(__file__).resolve().parents[1] / "examples/identifiers.png"
    response = client.post(
        "/field/scan",
        files={"file": (sample.name, sample.read_bytes(), "image/png")},
        data={"use_vision": str(vision).lower()},
    )
    assert response.status_code == 200, response.text
    body = response.json()
    values = {c["value"] for c in body["candidates"]}
    assert "P-TEST" in values, body
    assert "京A12345" in values, body
    assert body["engine"] == "rapidocr", body
    if vision:
        assert body["vision_model"] and body["layout"], body
    return {
        "sample": sample.name,
        "candidates": sorted(values),
        "engine": body["engine"],
        "line_count": body["line_count"],
        "layout": body["layout"],
        "vision_model": body.get("vision_model"),
    }


if __name__ == "__main__":
    main()
