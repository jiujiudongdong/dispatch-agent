"""质量打分：三维（完整度 / 规范度 / 时效性）。

规则（见 docs/TRAE_TASKS.md 第 3 段）：
- 每维 0~100，总分按权重加权（0.4 / 0.4 / 0.2）
- 总分低于 quality_threshold（RunConfig，默认 60）标记 rejected：
  不阻断入库，但必须记录原因（reasons）
- 异常不吞：先记 trace_id 与原始异常，再抛 QualityError
"""

from __future__ import annotations

import re
from dataclasses import dataclass, field
from datetime import datetime

from agentkit.common.config import RunConfig
from agentkit.common.errors import QualityError
from agentkit.common.trace import TraceLogger
from agentkit.data_platform.chunker import Chunk, count_tokens

# 规范动词（中性规则词，覆盖"应当/必须/不得"等规范表述）
_NORM_VERBS = ("应当", "必须", "不得", "严禁", "不应", "宜", "方可")
_PLACEHOLDER_RE = re.compile(r"TODO|TBD|XXX|\?\?\?|\ufffd")
_YEAR_RE = re.compile(r"(?:19|20)\d{2}")

_WEIGHT_COMPLETENESS = 0.4
_WEIGHT_NORMATIVITY = 0.4
_WEIGHT_TIMELINESS = 0.2


@dataclass
class QualityScore:
    """单个分块的质量评分。"""

    chunk_id: str
    completeness: int
    normativity: int
    timeliness: int
    total: int
    rejected: bool
    reasons: list[str] = field(default_factory=list)


def _completeness(chunk: Chunk) -> int:
    """完整度：长度、句末完整、有无标题、有无编号/数字。"""
    score = 0
    tokens = count_tokens(chunk.text)
    if tokens >= 30:
        score += 40
    elif tokens >= 10:
        score += 20
    if chunk.text.rstrip().endswith(("。", "；", ";", "！", "？", ".")):
        score += 20
    if chunk.clause:
        score += 20
    if chunk.nums or re.search(r"\d", chunk.text):
        score += 20
    return min(score, 100)


def _normativity(chunk: Chunk) -> int:
    """规范度：规范动词、编号、无占位符/乱码。"""
    score = 0
    if any(v in chunk.text for v in _NORM_VERBS):
        score += 40
    if chunk.nums:
        score += 30
    if not _PLACEHOLDER_RE.search(chunk.text):
        score += 30
    return min(score, 100)


def _timeliness(text: str, current_year: int) -> int:
    """时效性：取文本中最晚年份，按距今差距分档。无年份给中性分。"""
    years = [int(y) for y in _YEAR_RE.findall(text)]
    if not years:
        return 50
    gap = current_year - max(years)
    if gap <= 3:
        return 100
    if gap <= 5:
        return 80
    if gap <= 10:
        return 60
    return 40


def score_chunk(chunk: Chunk, config: RunConfig) -> QualityScore:
    """对单个分块打分。"""
    logger = TraceLogger(trace_id=config.trace_id, node="quality")
    try:
        completeness = _completeness(chunk)
        normativity = _normativity(chunk)
        timeliness = _timeliness(f"{chunk.clause} {chunk.text}", datetime.now().year)
        total = int(
            round(
                completeness * _WEIGHT_COMPLETENESS
                + normativity * _WEIGHT_NORMATIVITY
                + timeliness * _WEIGHT_TIMELINESS
            )
        )
        reasons: list[str] = []
        if completeness < 60:
            reasons.append(f"完整度偏低({completeness})")
        if normativity < 60:
            reasons.append(f"规范度偏低({normativity})")
        if timeliness < 60:
            reasons.append(f"时效性偏低({timeliness})")
        rejected = total < config.quality_threshold
    except Exception as exc:  # noqa: BLE001 - 统一转换为业务异常
        logger.error("quality score failed", chunk_id=chunk.chunk_id, error=repr(exc))
        raise QualityError(
            f"质量打分失败: {chunk.chunk_id}", trace_id=logger.trace_id, cause=exc
        ) from exc

    if rejected:
        logger.warning(
            "chunk rejected",
            chunk_id=chunk.chunk_id,
            total=total,
            reasons=reasons,
        )
    return QualityScore(
        chunk_id=chunk.chunk_id,
        completeness=completeness,
        normativity=normativity,
        timeliness=timeliness,
        total=total,
        rejected=rejected,
        reasons=reasons,
    )


def score_chunks(chunks: list[Chunk], config: RunConfig) -> list[QualityScore]:
    """批量打分（顺序与输入一致，不阻断入库）。"""
    return [score_chunk(c, config) for c in chunks]
