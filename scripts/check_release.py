"""独立克隆验证。使用合成名单、随仓库发布的 PDF 和临时数据库。"""

import os
from pathlib import Path
from tempfile import TemporaryDirectory


def main():
    with TemporaryDirectory() as temp:
        os.environ["SQLITE_PATH"] = str(Path(temp) / "check.db")
        os.environ["FIELD_REGISTRY_FILE"] = ""
        from fastapi.testclient import TestClient

        from api.main import app

        root = Path(__file__).resolve().parents[1]
        # field 接口限定回环客户端与同源地址。
        with TestClient(app, base_url="http://127.0.0.1") as client:
            assert client.get("/").status_code == 200
            request = {"kind": "person", "value": "P-TEST", "confirmed": False}
            assert client.post("/field/check", json=request).status_code == 422
            request["confirmed"] = True
            result = client.post("/field/check", json=request).json()
            assert result["status"] == "pending_review"
            request["value"] = "P-OTHER"
            assert client.post("/field/check", json=request).json()["status"] == "no_match"
            pdf = (root / "examples/reference.pdf").read_bytes()
            result = client.post(
                "/field/reference",
                files={"file": ("reference.pdf", pdf)},
                data={"keywords": "录像 保存"},
            ).json()
            assert result["matches"] and "回放" in result["matches"][0]["text"]
            answer = client.post("/chat", json={"question": "如何保存录像？"})
            assert "本机原型操作指南" in answer.text
        print("PASS: synthetic registry, confirmation, PDF lookup and offline guides.")


if __name__ == "__main__":
    main()
