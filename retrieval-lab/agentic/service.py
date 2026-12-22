"""Loopback-only, read-only retrieval endpoint for the frozen exercise corpus."""

import sys
import threading
import time
from fastapi import FastAPI
from fastapi.responses import FileResponse
from pydantic import BaseModel, Field
import uvicorn
from engine import Engine
from corpus import ROOT

app = FastAPI(title="现场协作检索实验")
v2 = "--v2" in sys.argv
if v2:
    from adaptive import Adaptive

    engine = Adaptive()
else:
    engine = Engine()
lock = threading.Lock()


class Query(BaseModel):
    question: str = Field(min_length=1, max_length=600, pattern=r"\S")


@app.post("/retrieve")
def retrieve(body: Query):
    with lock:
        start = time.perf_counter()
        result = engine.search(body.question)
        result["elapsed_ms"] = round(1000 * (time.perf_counter() - start), 2)
        result["context"] = (
            [h["text"] for h in result["hits"]]
            if result["status"] == "sufficient"
            else []
        )
        return result


@app.get("/")
def home():
    return FileResponse(ROOT / ("二轮检索对照.html" if v2 else "检索验收.html"))


if __name__ == "__main__":
    uvicorn.run(app, host="127.0.0.1", port=8017 if v2 else 8016)
