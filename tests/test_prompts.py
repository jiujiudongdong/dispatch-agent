"""prompts 单元测试：六模板存在、version 头、五段结构、渲染与版本校验。"""

from __future__ import annotations

import pytest

from agentkit.common.errors import PromptError
from app.prompts.loader import REQUIRED_SECTIONS, load_prompt, render, template_sections

TEMPLATE_NAMES = (
    "rewrite",
    "intent",
    "answer",
    "answer_batch",
    "answer_span",
    "answer_focused",
    "select_focused",
    "repair_focused",
    "answer_quotes",
    "answer_retry",
    "verify",
    "verify_brief",
    "verify_focused",
    "route_label",
    "judge_excerpts",
    "fallback",
    "compress",
)


@pytest.mark.parametrize("name", TEMPLATE_NAMES)
def test_template_has_version_and_five_sections(name):
    template = load_prompt(name)
    assert template.version == "v1"
    assert template_sections(template) == list(REQUIRED_SECTIONS)


def test_render_replaces_placeholders():
    template = load_prompt("rewrite")
    text = render(template, question="示例问题？")
    assert "示例问题？" in text
    assert "{{question}}" not in text


def test_render_keeps_unknown_placeholder():
    template = load_prompt("rewrite")
    text = render(template, other="x")
    assert "{{question}}" in text


def test_version_mismatch_raises():
    with pytest.raises(PromptError):
        load_prompt("rewrite", expected_version="v9")


def test_missing_template_raises():
    with pytest.raises(PromptError):
        load_prompt("not_exists_template")
