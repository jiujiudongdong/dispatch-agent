"""Download and verify configured Ollama models through the local service."""

from __future__ import annotations

import argparse
import json
import os
from pathlib import Path

import httpx
from dotenv import load_dotenv


def main():
    load_dotenv(Path(__file__).resolve().parents[1] / ".env")
    parser = argparse.ArgumentParser()
    parser.add_argument("--vision-only", action="store_true")
    args = parser.parse_args()
    models = [os.environ.get("VISION_MODEL", "qwen3-vl:2b")]
    if not args.vision_only:
        models.extend(
            [
                os.environ.get("MODEL_NAME", "qwen3:4b-instruct-2507-q4_K_M"),
                os.environ.get("VERIFY_MODEL_NAME")
                or os.environ.get("MODEL_NAME", "qwen3:4b-instruct-2507-q4_K_M"),
                os.environ.get("EMBEDDING_MODEL", "nomic-embed-text"),
            ]
        )
    with httpx.Client(
        base_url="http://127.0.0.1:11434", trust_env=False, timeout=httpx.Timeout(1800, connect=5)
    ) as client:
        client.get("/api/tags").raise_for_status()
        for model in dict.fromkeys(models):
            if not model or "cloud" in model.lower():
                raise ValueError("A local model tag is required")
            print("Preparing " + model, flush=True)
            last = None
            with client.stream("POST", "/api/pull", json={"model": model}) as response:
                response.raise_for_status()
                for line in response.iter_lines():
                    row = json.loads(line)
                    if "error" in row:
                        raise RuntimeError(row["error"])
                    step = (
                        row["status"],
                        int(100 * row.get("completed", 0) / max(1, row.get("total", 1))) // 10,
                    )
                    if step != last:
                        print(row["status"], step[1] * 10, flush=True)
                        last = step
            result = client.post("/api/show", json={"model": model})
            result.raise_for_status()
            if model == models[0] and "vision" not in result.json().get("capabilities", []):
                raise RuntimeError("Selected model does not support image input")
            print("Ready " + model, flush=True)


if __name__ == "__main__":
    main()
