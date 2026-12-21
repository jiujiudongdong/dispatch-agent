import httpx
import pytest
from PIL import Image

from agentkit import media
from agentkit.risk_platform import Violation


def test_constrained_local_vision(monkeypatch):
    monkeypatch.setenv("VISION_MODEL", "sample:local")

    def call(client, url, json):
        assert str(client.base_url).startswith("http://127.0.0.1:11434")
        assert json["messages"][1]["images"][0] and json["format"]["additionalProperties"] is False
        return httpx.Response(
            200,
            json={"message": {"content": '{"kind":"文档","quality":"清晰","regions":["正文"]}'}},
            request=httpx.Request("POST", "http://localhost"),
        )

    monkeypatch.setattr(httpx.Client, "post", call)
    assert media.describe(Image.new("RGB", (12, 10)), "版面").kind == "文档"


def test_vision_invalid_output(monkeypatch):
    monkeypatch.setenv("VISION_MODEL", "sample:local")

    def call(*args, **kwargs):
        return httpx.Response(
            200,
            json={"message": {"content": '{"kind":"任意输出"}'}},
            request=httpx.Request("POST", "http://localhost"),
        )

    monkeypatch.setattr(httpx.Client, "post", call)
    with pytest.raises(Violation, match="VISION_INVALID"):
        media.describe(Image.new("RGB", (12, 10)), "版面")
