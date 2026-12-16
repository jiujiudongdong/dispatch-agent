"""parser 单元测试：全部使用构造的合成文本，不依赖 Ollama / Qdrant / 真实 PDF。"""

from __future__ import annotations

import time

import pytest

from agentkit.common.config import RunConfig
from agentkit.common.errors import ParseError
from agentkit.data_platform.parser import (
    PageText,
    parse_document,
    parse_docx,
    parse_pages,
)


def _page(no: int, lines: list[str]) -> PageText:
    return PageText(page_no=no, lines=lines)


def _parse_with_retry(fn, *args, attempts: int = 5, **kwargs):
    """本机安全代理会间歇性拦截文档读取，读失败时短暂重试（不放宽断言）。"""
    last: Exception | None = None
    for _ in range(attempts):
        try:
            return fn(*args, **kwargs)
        except ParseError as exc:
            last = exc
            time.sleep(0.2)
    assert last is not None
    raise last


def test_strip_headers_footers_across_pages():
    pages = [
        _page(
            1, ["合成测试规范（试行）", "第一章 总则", "第一条 本规范适用于合成测试数据。", "- 1 -"]
        ),
        _page(2, ["合成测试规范（试行）", "第二条 本规范仅用于测试。", "- 2 -"]),
        _page(3, ["合成测试规范（试行）", "第二章 实施细则", "第三条 其余内容。", "- 3 -"]),
    ]
    doc = parse_pages(pages, RunConfig())
    assert "合成测试规范（试行）" not in doc.text
    assert "- 1 -" not in doc.text
    assert "- 3 -" not in doc.text
    assert doc.meta["dropped_lines"] >= 6
    assert any(b.kind == "heading" and b.level == 1 for b in doc.blocks)


def test_blank_page_dropped():
    pages = [
        _page(1, ["第一条 有效内容。"]),
        _page(2, ["   ", ""]),
    ]
    doc = parse_pages(pages, RunConfig())
    assert doc.meta["page_count"] == 2
    assert doc.meta["blank_pages"] == 1
    assert "有效内容" in doc.text


def test_watermark_removed():
    pages = [_page(1, ["内部资料", "第一条 正文内容。", "仅供参考"])]
    doc = parse_pages(pages, RunConfig())
    assert "内部资料" not in doc.text
    assert "仅供参考" not in doc.text
    assert "正文内容" in doc.text


def test_table_extracted_with_summary():
    pages = [
        _page(
            1,
            [
                "第一条 参数要求见下表。",
                "参数名称  取值范围  说明",
                "采样间隔  1~60  秒",
                "重试次数  0~3  次",
            ],
        )
    ]
    doc = parse_pages(pages, RunConfig())
    assert len(doc.tables) == 1
    table = doc.tables[0]
    assert table.rows[0] == ["参数名称", "取值范围", "说明"]
    assert len(table.rows) == 3
    assert "共 3 行 × 3 列" in table.summary
    assert "参数名称" in table.summary
    assert any(b.kind == "table" for b in doc.blocks)


def test_paragraph_lines_merged_for_cjk():
    pages = [_page(1, ["这是被硬换行拆开的", "中文段落内容。"])]
    doc = parse_pages(pages, RunConfig())
    paragraphs = [b.text for b in doc.blocks if b.kind == "paragraph"]
    assert paragraphs
    assert "拆开的中文段落" in paragraphs[-1]


def test_clause_heading_levels():
    pages = [
        _page(
            1,
            [
                "第一章 总则",
                "第一条 内容甲。",
                "第二条 内容乙。",
                "第二章 规范要求",
                "2.1 细项要求甲。",
            ],
        )
    ]
    doc = parse_pages(pages, RunConfig())
    levels = {b.text: b.level for b in doc.blocks if b.kind == "heading"}
    assert levels["第一章 总则"] == 1
    assert levels["第一条 内容甲。"] == 3
    assert levels["2.1 细项要求甲。"] == 2


def test_parse_docx_blocks_and_table(tmp_path):
    from docx import Document

    document = Document()
    document.add_heading("第一章 总则", level=1)
    document.add_paragraph("第一条 本规范适用于合成测试场景。")
    table = document.add_table(rows=2, cols=2)
    table.cell(0, 0).text = "参数"
    table.cell(0, 1).text = "取值"
    table.cell(1, 0).text = "阈值"
    table.cell(1, 1).text = "60"
    document.add_paragraph("第二条 其余要求。")

    path = tmp_path / "sample.docx"
    document.save(str(path))

    doc = _parse_with_retry(parse_docx, path, RunConfig())
    assert doc.meta["format"] == "docx"
    assert doc.blocks[0].kind == "heading"
    assert doc.blocks[0].level == 1
    assert len(doc.tables) == 1
    assert doc.tables[0].rows[1] == ["阈值", "60"]
    assert "共 2 行 × 2 列" in doc.tables[0].summary
    assert "第二条 其余要求。" in doc.text


def test_parse_document_dispatch_docx(tmp_path):
    from docx import Document

    document = Document()
    document.add_paragraph("第一条 分发测试。")
    path = tmp_path / "a.docx"
    document.save(str(path))
    doc = _parse_with_retry(parse_document, path, RunConfig())
    assert doc.meta["format"] == "docx"


def test_missing_file_raises_parse_error():
    with pytest.raises(ParseError) as ei:
        parse_document("not_exists_anywhere.pdf", RunConfig())
    assert ei.value.trace_id


def test_trace_id_propagates_to_error():
    with pytest.raises(ParseError) as ei:
        parse_document("not_exists_anywhere.docx", RunConfig(trace_id="trace-fixed-001"))
    assert ei.value.trace_id == "trace-fixed-001"


def test_unsupported_suffix_raises(tmp_path):
    path = tmp_path / "a.txt"
    path.write_text("hello", encoding="utf-8")
    with pytest.raises(ParseError):
        parse_document(path, RunConfig())


def test_unsupported_doc_raises(tmp_path):
    path = tmp_path / "a.doc"
    path.write_bytes(b"\xd0\xcf\x11\xe0")
    with pytest.raises(ParseError) as ei:
        parse_document(path, RunConfig())
    assert ei.value.trace_id
