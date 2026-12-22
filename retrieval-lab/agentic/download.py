import requests
import hashlib
import concurrent.futures
import time
from pathlib import Path

base = "https://huggingface.co/cross-encoder/mmarco-mMiniLMv2-L12-H384-v1/resolve/main/"
n = 118620016
step = 2097152
root = Path(__file__).resolve().parent / "models"
root.mkdir(exist_ok=True)
token = root / "tokenizer.json"
expected = "62c24cdc13d4c9952d63718d6c9fa4c287974249e16b7ade6d5a85e7bbb75626"
if not token.exists() or hashlib.sha256(token.read_bytes()).hexdigest() != expected:
    r = requests.get(base + "tokenizer.json", timeout=120)
    r.raise_for_status()
    if hashlib.sha256(r.content).hexdigest() != expected:
        raise ValueError("tokenizer")
    token.write_bytes(r.content)
if (root / "rerank.onnx").exists() and hashlib.sha256(
    (root / "rerank.onnx").read_bytes()
).hexdigest() == "6c2513767fb63d008a4377bef7a7a3555433d9436342bb53e35a3a72ffc52d4b":
    raise SystemExit(0)


def get(i):
    p = root / str(i)
    j = min(i + step, n) - 1
    if p.exists() and p.stat().st_size == j - i + 1:
        return
    for attempt in range(6):
        try:
            r = requests.get(
                base + "onnx/model_quint8_avx2.onnx",
                headers={"Range": f"bytes={i}-{j}"},
                timeout=40,
            )
            if (
                r.status_code == 206
                and r.headers["Content-Range"] == f"bytes {i}-{j}/{n}"
                and len(r.content) == j - i + 1
            ):
                p.write_bytes(r.content)
                return
        except Exception:
            pass
        time.sleep(2)
    raise ValueError(i)


with concurrent.futures.ThreadPoolExecutor(10) as ex:
    list(ex.map(get, range(0, n, step)))
data = b"".join((root / str(i)).read_bytes() for i in range(0, n, step))
assert (
    hashlib.sha256(data).hexdigest()
    == "6c2513767fb63d008a4377bef7a7a3555433d9436342bb53e35a3a72ffc52d4b"
)
(root / "rerank.onnx").write_bytes(data)
for i in range(0, n, step):
    (root / str(i)).unlink()
print("verified")
