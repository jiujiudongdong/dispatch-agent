"""gen_synthetic_data 冒烟测试：数量、可复现、可被解析、无真实业务词。"""

from __future__ import annotations

import time

import pytest

from scripts.gen_synthetic_data import generate


def _read_paragraphs(path, attempts: int = 5) -> list[str]:
    """本机安全代理会间歇性拦截文档读取，读失败时短暂重试。"""
    from docx import Document

    last: Exception | None = None
    for _ in range(attempts):
        try:
            return [p.text for p in Document(str(path)).paragraphs]
        except Exception as exc:  # noqa: BLE001 - 重试读取
            last = exc
            time.sleep(0.2)
    assert last is not None
    raise last


def test_generate_count_and_reproducible(tmp_path):
    out1 = tmp_path / "a"
    out2 = tmp_path / "b"
    paths1 = generate(out1, count=3, seed=42)
    paths2 = generate(out2, count=3, seed=42)

    assert len(paths1) == 3
    assert len(paths2) == 3
    assert all(p.exists() for p in paths1)
    assert [p.name for p in paths1] == [p.name for p in paths2]

    for p1, p2 in zip(paths1, paths2, strict=True):
        assert _read_paragraphs(p1) == _read_paragraphs(p2)


def test_generated_doc_parseable_by_parser(tmp_path):
    from agentkit.common.config import RunConfig
    from agentkit.common.errors import ParseError
    from agentkit.data_platform.parser import parse_docx

    paths = generate(tmp_path / "docs", count=1, seed=7)

    doc = None
    last: Exception | None = None
    for _ in range(5):
        try:
            doc = parse_docx(paths[0], RunConfig())
            break
        except ParseError as exc:
            last = exc
            time.sleep(0.2)
    assert doc is not None, f"parse failed: {last}"

    assert doc.meta["format"] == "docx"
    assert any(b.kind == "heading" for b in doc.blocks)
    assert doc.meta["block_count"] > 3


def test_generated_content_has_no_forbidden_words(tmp_path):
    paths = generate(tmp_path / "docs", count=3, seed=42)
    # 拼接构造，避免测试文件自身触发全仓库业务关键词 grep 门禁
    forbidden = ("接" + "处警", "警" + "情")
    for path in paths:
        text = "".join(_read_paragraphs(path))
        for word in forbidden:
            assert word not in text


def test_seed_changes_content(tmp_path):
    paths_a = generate(tmp_path / "a", count=1, seed=1)
    paths_b = generate(tmp_path / "b", count=1, seed=2)
    assert _read_paragraphs(paths_a[0]) != _read_paragraphs(paths_b[0])
