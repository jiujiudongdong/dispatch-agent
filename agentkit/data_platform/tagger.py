"""四维打标：层级 / 行业 / 时间 / 类型。

规则（见 docs/TRAE_TASKS.md 第 2 段）：
- 规则关键词优先（模块级规则表，可审计），命中不到一律标 other
- 文号、编号抽取进 nums（与 chunker 共用同一实现，保证口径一致）
- 异常不吞：先记 trace_id 与原始异常，再抛 TagError

标签取值使用英文 code 便于索引过滤，中文含义见各规则表注释。
"""

from __future__ import annotations

import re
from dataclasses import dataclass, field

from agentkit.common.config import RunConfig
from agentkit.common.errors import TagError
from agentkit.common.trace import TraceLogger
from agentkit.data_platform.chunker import Chunk, extract_nums

# 层级规则（按顺序 first-match）：
# national_std 国家标准 / industry_std 行业标准 / enterprise_std 企业标准 /
# law 法律 / regulation 行政法规 / department_rule 部门规章 / local_rule 地方规定
LEVEL_RULES: tuple[tuple[str, tuple[str, ...]], ...] = (
    ("national_std", ("GB/T", "GB ", "国家标准")),
    ("industry_std", ("行业标准", "行标", "DL/T", "JGJ")),
    ("enterprise_std", ("企业标准", "Q/")),
    ("law", ("中华人民共和国", "法释", "法律")),
    ("regulation", ("条例",)),
    ("department_rule", ("办法", "规章", "部令")),
    ("local_rule", ("地方", "省", "自治区")),
)

# 行业规则（按顺序 first-match，全部为中性示例行业词）
INDUSTRY_RULES: tuple[tuple[str, tuple[str, ...]], ...] = (
    ("power", ("电力", "电网", "变电")),
    ("water", ("水利", "水库", "防汛")),
    ("transport", ("交通", "公路", "铁路")),
    ("construction", ("建筑", "市政", "施工")),
    ("info", ("信息", "网络", "数据", "软件")),
    ("environment", ("环境", "排放", "污染")),
    ("energy", ("能源", "节能")),
)

# 类型规则（按顺序 first-match）：标准 / 规范 / 办法 / 细则 / 指南 / 规程 / 规定
TYPE_RULES: tuple[tuple[str, tuple[str, ...]], ...] = (
    ("standard", ("标准",)),
    ("spec", ("规范",)),
    ("method", ("办法",)),
    ("rule_detail", ("细则",)),
    ("guide", ("指南",)),
    ("regulation", ("规程",)),
    ("provision", ("规定",)),
)

_YEAR_RE = re.compile(r"(?:19|20)\d{2}(?:[-年./]\d{1,2})?")


@dataclass
class Tags:
    """四维标签 + 文号/编号。"""

    level: str
    industry: str
    time: str
    type: str
    nums: list[str] = field(default_factory=list)


@dataclass
class TaggedChunk:
    """带标签的分块（供索引入库使用）。"""

    chunk: Chunk
    tags: Tags


def _first_match(text: str, rules: tuple[tuple[str, tuple[str, ...]], ...]) -> str:
    for value, keywords in rules:
        if any(k in text for k in keywords):
            return value
    return "other"


def _extract_time(text: str) -> str:
    m = _YEAR_RE.search(text)
    if not m:
        return "other"
    raw = m.group(0).replace("年", "-").replace(".", "-").replace("/", "-")
    return raw.rstrip("-")


def tag_text(text: str, config: RunConfig) -> Tags:
    """对任意文本打四维标签。输入非法时抛 TagError。"""
    if not isinstance(text, str):
        raise TagError("tag_text 输入必须为字符串", trace_id=config.trace_id)
    return Tags(
        level=_first_match(text, LEVEL_RULES),
        industry=_first_match(text, INDUSTRY_RULES),
        time=_extract_time(text),
        type=_first_match(text, TYPE_RULES),
        nums=extract_nums(text),
    )


def tag_chunk(chunk: Chunk, config: RunConfig) -> TaggedChunk:
    """对单个分块打标；标题（clause）优先参与匹配。"""
    logger = TraceLogger(trace_id=config.trace_id, node="tagger")
    try:
        tags = tag_text(f"{chunk.clause}\n{chunk.text}", config)
        # 合并分块时已抽出的 nums，保序去重
        merged = list(chunk.nums)
        for n in tags.nums:
            if n not in merged:
                merged.append(n)
        tags.nums = merged
    except TagError:
        raise
    except Exception as exc:  # noqa: BLE001 - 统一转换为业务异常
        logger.error("tag failed", chunk_id=chunk.chunk_id, error=repr(exc))
        raise TagError(f"打标失败: {chunk.chunk_id}", trace_id=logger.trace_id, cause=exc) from exc
    logger.info("tag done", chunk_id=chunk.chunk_id, level=tags.level, type=tags.type)
    return TaggedChunk(chunk=chunk, tags=tags)


def tag_chunks(chunks: list[Chunk], config: RunConfig) -> list[TaggedChunk]:
    """批量打标（顺序与输入一致）。"""
    return [tag_chunk(c, config) for c in chunks]
