"""quality 单元测试：合成分块构造，不依赖外部服务。"""

from __future__ import annotations

from datetime import datetime

from agentkit.common.config import RunConfig
from agentkit.data_platform.chunker import Chunk
from agentkit.data_platform.quality import score_chunk, score_chunks


def _chunk(text: str, clause: str = "", nums: list[str] | None = None) -> Chunk:
    return Chunk(
        chunk_id="q:p0",
        parent_id=None,
        file="合成规范.docx",
        clause=clause,
        text=text,
        nums=nums or [],
    )


def _good_chunk() -> Chunk:
    year = datetime.now().year
    text = (
        "为了规范合成测试数据的处理流程，相关参数取值应满足示例约定，"
        f"实施过程必须保留必要记录以便核查，本要求自{year}年起执行，"
        "如遇特殊情况不得擅自变更示例流程。"
    )
    return _chunk(text, clause="第一条 基本要求", nums=["GB/T 19001-2016"])


def test_good_chunk_not_rejected():
    score = score_chunk(_good_chunk(), RunConfig())
    assert score.total >= 80
    assert score.rejected is False
    assert score.completeness >= 80
    assert score.normativity >= 80
    assert score.timeliness == 100


def test_bad_chunk_rejected_with_reasons():
    score = score_chunk(_chunk("TODO"), RunConfig())
    assert score.rejected is True
    assert score.total < 60
    assert score.reasons


def test_scores_within_range():
    for chunk in (_good_chunk(), _chunk("短"), _chunk("包含占位符 XXX 的文本。")):
        score = score_chunk(chunk, RunConfig())
        for dim in (score.completeness, score.normativity, score.timeliness):
            assert 0 <= dim <= 100
        assert 0 <= score.total <= 100


def test_threshold_is_config_driven():
    chunk = _good_chunk()
    strict = score_chunk(chunk, RunConfig(quality_threshold=101))
    loose = score_chunk(chunk, RunConfig(quality_threshold=0))
    assert strict.rejected is True
    assert loose.rejected is False


def test_old_document_low_timeliness():
    chunk = _chunk("本要求自1999年起执行，相关参数应满足示例约定。", clause="第一条")
    score = score_chunk(chunk, RunConfig())
    assert score.timeliness == 40


def test_placeholder_hurts_normativity():
    clean = score_chunk(_chunk("相关参数应满足示例约定。"), RunConfig())
    dirty = score_chunk(_chunk("相关参数应满足示例约定，TODO 补充。"), RunConfig())
    assert dirty.normativity < clean.normativity


def test_batch_order_preserved():
    chunks = [_good_chunk(), _chunk("TODO")]
    scores = score_chunks(chunks, RunConfig())
    assert [s.chunk_id for s in scores] == [c.chunk_id for c in chunks]
    assert scores[0].rejected is False
    assert scores[1].rejected is True


def test_deterministic():
    chunk = _good_chunk()
    assert score_chunk(chunk, RunConfig()) == score_chunk(chunk, RunConfig())
