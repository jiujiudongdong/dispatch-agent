import hashlib
import json
import re
import zipfile
from pathlib import Path
from xml.etree import ElementTree as ET
import numpy as np

ROOT = Path(__file__).resolve().parent
LAB = ROOT.parent
MODEL = ROOT / "models"


def load(name):
    return json.loads((LAB / name).read_text(encoding="utf-8-sig"))


def digest(path):
    return hashlib.sha256(path.read_bytes()).hexdigest()


def check(name):
    expected = load("冻结清单.json")["sha256"][name]
    path = LAB / name.replace("\\", "/")
    if digest(path) != expected:
        raise ValueError(f"冻结文件已变化 {name}")
    return path


def corpus():
    rows = []
    ns = "{http://schemas.openxmlformats.org/wordprocessingml/2006/main}"
    for name in sorted(load("冻结清单.json")["sha256"]):
        if not name.endswith(".docx"):
            continue
        path = check(name)
        with zipfile.ZipFile(path) as z:
            doc = ET.fromstring(z.read("word/document.xml"))
        for i, p in enumerate(doc.iter(ns + "p"), 1):
            text = "".join(n.text or "" for n in p.iter(ns + "t")).strip()
            if not text:
                continue
            code = re.match(r"XR\d+", text)
            if not code:
                raise ValueError((path, i, text[:30]))
            rows.append(dict(file=path.name, block=i, code=code[0], text=text))
    if len(rows) != 997:
        raise ValueError(len(rows))
    return rows


def encoder():
    from sentence_transformers import SentenceTransformer
    import torch

    torch.set_num_threads(5)
    return SentenceTransformer(
        "BAAI/bge-small-zh-v1.5", device="cpu", local_files_only=True
    )


if __name__ == "__main__":
    rows = corpus()
    print(len(rows), len({r["code"] for r in rows}), flush=True)
    m = encoder()
    vec = m.encode(
        [r["text"] for r in rows],
        batch_size=24,
        show_progress_bar=False,
        normalize_embeddings=True,
    )
    np.save(MODEL / "docs.npy", vec, allow_pickle=False)
    print(vec.shape)
