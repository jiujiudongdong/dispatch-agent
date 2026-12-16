"""chunker 单元测试：合成文本构造，不依赖 Ollama / Qdrant / 真实文件。"""

from __future__ import annotations

from agentkit.common.config import RunConfig
from agentkit.data_platform.chunker import (
    chunk_document,
    count_tokens,
    extract_nums,
)
from agentkit.data_platform.parser import PageText, ParsedDoc, parse_pages


def _page(no: int, lines: list[str]) -> PageText:
    return PageText(page_no=no, lines=lines)


def _doc_from_lines(lines: list[str], source: str = "合成规范.docx") -> ParsedDoc:
    doc = parse_pages([_page(1, lines)], RunConfig())
    doc.meta["source"] = source
    return doc


def _long_sentences(n: int) -> str:
    return "".join(f"第{i}句规定了合成测试数据的处理要求。" for i in range(1, n + 1))


def test_parent_child_links_and_ids_unique():
    doc = _doc_from_lines(["第一章 总则", _long_sentences(30)])
    chunks = chunk_document(doc, RunConfig())

    parents = [c for c in chunks if c.parent_id is None]
    children = [c for c in chunks if c.parent_id is not None]
    assert parents and children

    ids = [c.chunk_id for c in chunks]
    assert len(ids) == len(set(ids))

    parent_ids = {c.chunk_id for c in parents}
    for child in children:
        assert child.parent_id in parent_ids

    assert all(count_tokens(p.text) <= 800 for p in parents)
    assert all(count_tokens(c.text) <= 200 for c in children)


def test_adjacent_children_share_overlap():
    doc = _doc_from_lines(["第一章 总则", _long_sentences(30)])
    chunks = chunk_document(doc, RunConfig())

    parent_id = chunks[0].chunk_id
    children = [c for c in chunks if c.parent_id == parent_id]
    assert len(children) > 1

    # 子块以整句重叠：后一子块应以"前一子块的某个后缀"开头，且重叠量不超过配置
    prev, nxt = children[0].text, children[1].text
    suffix = ""
    for i in range(len(prev)):
        if nxt.startswith(prev[i:]):
            suffix = prev[i:]
            break
    assert suffix
    assert count_tokens(suffix) <= 50


def test_heading_boundaries_are_respected():
    doc = _doc_from_lines(
        [
            "第一章 总则",
            "第一条 适用范围甲。",
            "内容甲补充说明。",
            "第二章 附则",
            "第二条 适用范围乙。",
            "内容乙补充说明。",
        ]
    )
    chunks = chunk_document(doc, RunConfig())
    parents = [c for c in chunks if c.parent_id is None]
    by_clause = {p.clause: p.text for p in parents}

    assert "第一章 总则" in by_clause
    assert "第一条 适用范围甲。" in by_clause
    assert "内容甲补充说明。" in by_clause["第一条 适用范围甲。"]
    assert "内容乙补充说明。" not in by_clause["第一条 适用范围甲。"]
    assert "内容乙补充说明。" in by_clause["第二条 适用范围乙。"]


def test_table_is_standalone_chunk():
    doc = _doc_from_lines(
        [
            "第一章 总则",
            "第一条 参数要求。",
            "参数名称  取值范围  说明",
            "采样间隔  1~60  秒",
            "重试次数  0~3  次",
        ]
    )
    chunks = chunk_document(doc, RunConfig())

    table_chunks = [c for c in chunks if ":t" in c.chunk_id]
    assert len(table_chunks) == 1
    table = table_chunks[0]
    assert table.parent_id is None
    assert table.clause == "第一条 参数要求。"
    assert "表头为 参数名称、取值范围、说明" in table.text
    assert "采样间隔 | 1~60 | 秒" in table.text

    # 表格行不应混入普通父块
    parents = [c for c in chunks if c.parent_id is None and ":t" not in c.chunk_id]
    assert all("采样间隔" not in p.text for p in parents)


def test_nums_extracted_into_chunk():
    doc = _doc_from_lines(["第一章 总则", "依据 GB/T 19001-2016 与 3.2.1 条要求执行。"])
    chunks = chunk_document(doc, RunConfig())
    all_nums = {n for c in chunks for n in c.nums}
    assert "GB/T 19001-2016" in all_nums
    assert "3.2.1" in all_nums


def test_config_drives_chunk_sizes():
    doc = _doc_from_lines(["第一章 总则", _long_sentences(40)])
    cfg = RunConfig(parent_chunk_size=120, child_chunk_size=40, chunk_overlap=10)
    chunks = chunk_document(doc, cfg)

    parents = [c for c in chunks if c.parent_id is None]
    children = [c for c in chunks if c.parent_id is not None]
    assert len(parents) > 1
    assert all(count_tokens(p.text) <= 120 for p in parents)
    assert all(count_tokens(c.text) <= 40 for c in children)


def test_single_huge_sentence_hard_sliced():
    doc = _doc_from_lines(["第一章 总则", "甲" * 500])
    chunks = chunk_document(doc, RunConfig())
    children = [c for c in chunks if c.parent_id is not None]
    assert children
    assert all(count_tokens(c.text) <= 200 for c in children)
    # 内容不丢：所有子块拼接后应覆盖 500 个"甲"
    assert sum(c.text.count("甲") for c in children) >= 500


def test_empty_doc_returns_no_chunks():
    doc = ParsedDoc(text="", blocks=[], tables=[], meta={})
    assert chunk_document(doc, RunConfig()) == []


def test_deterministic_output():
    doc = _doc_from_lines(["第一章 总则", _long_sentences(20)])
    first = [(c.chunk_id, c.text, tuple(c.nums)) for c in chunk_document(doc, RunConfig())]
    second = [(c.chunk_id, c.text, tuple(c.nums)) for c in chunk_document(doc, RunConfig())]
    assert first == second


def test_extract_nums_deduped():
    nums = extract_nums("GB/T 19001-2016、GB/T 19001-2016 与 3.2.1")
    assert nums == ["GB/T 19001-2016", "3.2.1"]
