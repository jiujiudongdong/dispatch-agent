"""提示词加载器：模板一律从 app/prompts/*.md 读取，禁止写在 py 里。

模板格式：
- 文件头 front-matter：`version: v1`
- 正文固定五段：角色定位 / 核心红线 / 回答规则 / 输出格式 / 兜底规则
- 占位符：{{变量名}}
"""

from __future__ import annotations

import re
from dataclasses import dataclass
from pathlib import Path

from agentkit.common.errors import PromptError

PROMPTS_DIR = Path(__file__).resolve().parent

REQUIRED_SECTIONS = ("角色定位", "核心红线", "回答规则", "输出格式", "兜底规则")

_VERSION_RE = re.compile(r"^---\s*\nversion:\s*(\S+)\s*\n---\s*\n", re.MULTILINE)
_PLACEHOLDER_RE = re.compile(r"\{\{\s*(\w+)\s*\}\}")


@dataclass
class PromptTemplate:
    name: str
    version: str
    body: str


def load_prompt(name: str, expected_version: str | None = None) -> PromptTemplate:
    """加载模板并校验 version；文件缺失/版本不符抛 PromptError。"""
    path = PROMPTS_DIR / f"{name}.md"
    if not path.exists():
        raise PromptError(f"提示词模板不存在: {path.name}")
    text = path.read_text(encoding="utf-8")
    match = _VERSION_RE.match(text)
    if not match:
        raise PromptError(f"提示词模板缺少 version 头: {path.name}")
    version = match.group(1).strip()
    if expected_version and version != expected_version:
        raise PromptError(
            f"提示词版本不匹配: {path.name} 期望 {expected_version} 实际 {version}"
        )
    body = text[match.end() :].strip()
    return PromptTemplate(name=name, version=version, body=body)


def render(template: PromptTemplate | str, **variables: str) -> str:
    """把 {{变量}} 替换为给定值；未提供的占位符保持原样。"""
    body = template.body if isinstance(template, PromptTemplate) else template
    return _PLACEHOLDER_RE.sub(
        lambda m: str(variables.get(m.group(1), m.group(0))), body
    )


def template_sections(template: PromptTemplate | str) -> list[str]:
    """返回模板正文中出现的五段标题（用于结构校验）。"""
    body = template.body if isinstance(template, PromptTemplate) else template
    found: list[str] = []
    for line in body.splitlines():
        stripped = line.strip().lstrip("#").strip()
        if stripped in REQUIRED_SECTIONS:
            found.append(stripped)
    return found
