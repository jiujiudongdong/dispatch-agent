"""tagger 单元测试：合成文本构造，不依赖外部服务。"""

from __future__ import annotations

import pytest

from agentkit.common.config import RunConfig
from agentkit.common.errors import TagError
from agentkit.data_platform.chunker import Chunk
from agentkit.data_platform.tagger import tag_chunk, tag_chunks, tag_text


def _chunk(text: str, clause: str = "", nums: list[str] | None = None) -> Chunk:
    return Chunk(
        chunk_id="t:p0",
        parent_id=None,
        file="合成规范.docx",
        clause=clause,
        text=text,
        nums=nums or [],
    )


@pytest.mark.parametrize(
    ("text", "expected"),
    [
        ("GB/T 19001-2016 合成测试要求", "national_std"),
        ("DL/T 5000 行业标准示例", "industry_std"),
        ("企业标准 Q/SYN 001-2020", "enterprise_std"),
        ("中华人民共和国示例法律", "law"),
        ("合成测试条例", "regulation"),
        ("示例管理办法", "department_rule"),
        ("某省地方规定", "local_rule"),
        ("无任何关键词的文本", "other"),
    ],
)
def test_level_rules(text, expected):
    assert tag_text(text, RunConfig()).level == expected


@pytest.mark.parametrize(
    ("text", "expected"),
    [
        ("电力系统合成测试", "power"),
        ("水利工程示例", "water"),
        ("交通与公路示例", "transport"),
        ("建筑施工示例", "construction"),
        ("数据与网络安全", "info"),
        ("环境排放示例", "environment"),
        ("能源与节能示例", "energy"),
        ("无行业词", "other"),
    ],
)
def test_industry_rules(text, expected):
    assert tag_text(text, RunConfig()).industry == expected


@pytest.mark.parametrize(
    ("text", "expected"),
    [
        ("合成测试标准", "standard"),
        ("合成测试规范", "spec"),
        ("示例办法", "method"),
        ("实施细则", "rule_detail"),
        ("操作指南", "guide"),
        ("示例规程", "regulation"),
        ("若干规定", "provision"),
        ("无类型词", "other"),
    ],
)
def test_type_rules(text, expected):
    assert tag_text(text, RunConfig()).type == expected


def test_time_extracted():
    assert tag_text("本文件于2020年发布。", RunConfig()).time == "2020"
    assert tag_text("2021-05 修订", RunConfig()).time.startswith("2021")
    assert tag_text("无日期信息", RunConfig()).time == "other"


def test_nums_collected():
    tags = tag_text("依据 GB/T 19001-2016 与 3.2.1 条执行。", RunConfig())
    assert "GB/T 19001-2016" in tags.nums
    assert "3.2.1" in tags.nums


def test_tag_chunk_merges_chunk_nums():
    chunk = _chunk("依据 GB/T 19001-2016 执行。", clause="第一条 基本要求", nums=["3.2.1"])
    tagged = tag_chunk(chunk, RunConfig())
    assert tagged.chunk is chunk
    assert "3.2.1" in tagged.tags.nums
    assert "GB/T 19001-2016" in tagged.tags.nums
    assert tagged.tags.nums.count("3.2.1") == 1


def test_clause_contributes_to_level():
    # 正文无层级词，标题给出层级线索
    chunk = _chunk("正文内容。", clause="GB/T 19001-2016 合成测试规范")
    tagged = tag_chunk(chunk, RunConfig())
    assert tagged.tags.level == "national_std"
    assert tagged.tags.type == "spec"


def test_tag_chunks_batch_ordered():
    chunks = [_chunk("合成测试规范文本"), _chunk("无关键词文本")]
    tagged = tag_chunks(chunks, RunConfig())
    assert [t.chunk.chunk_id for t in tagged] == [c.chunk_id for c in chunks]
    assert tagged[0].tags.type == "spec"
    assert tagged[1].tags.type == "other"


def test_non_string_input_raises_tag_error():
    with pytest.raises(TagError):
        tag_text(None, RunConfig())  # type: ignore[arg-type]


def test_deterministic():
    text = "GB/T 19001-2016 合成测试规范，2020年发布。"
    a = tag_text(text, RunConfig())
    b = tag_text(text, RunConfig())
    assert a == b
