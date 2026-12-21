"""现场核验。OCR 候选、人工确认、精确匹配三个步骤彼此独立。"""

from __future__ import annotations

import os
import re
import unicodedata
from datetime import UTC, datetime
from pathlib import Path
from typing import Literal, Protocol

from pydantic import AwareDatetime, BaseModel, ConfigDict, Field, StrictBool, ValidationError

from agentkit.media import Evidence
from agentkit.risk_platform import Violation

Kind = Literal["person", "vehicle"]
# 演示人员编号 / 演示车辆编号，以及常见七位或八位车牌形态。不做相似字符自动纠正。
PERSON = re.compile(r"(?<![A-Z0-9])P-[A-Z0-9]{4,10}(?![A-Z0-9])")
VEHICLE = re.compile(
    r"(?<![A-Z0-9])V-[A-Z0-9]{4,10}(?![A-Z0-9])|[京津沪渝冀豫云辽黑湘皖鲁新苏浙赣鄂桂甘晋蒙陕吉闽贵粤青藏川宁琼][A-HJ-NP-Z][A-HJ-NP-Z0-9]{5,6}(?![A-Z0-9])"
)


def normalize(value: str) -> str:
    return re.sub(r"[\s·]", "", unicodedata.normalize("NFKC", value).upper())


def candidates(image: Evidence) -> list[dict]:
    result = []
    for index, line in enumerate(image.lines):
        # 先保留相邻标识的边界，再消除标识内部 OCR 空格。避免 P-TEST V-TEST 变成 P-TESTV。
        raw = unicodedata.normalize("NFKC", line.text).upper()
        chunks = re.split(
            r"(?=[PV]\s*-)|(?=[京津沪渝冀豫云辽黑湘皖鲁新苏浙赣鄂桂甘晋蒙陕吉闽贵粤青藏川宁琼])",
            raw,
        )
        for chunk in chunks:
            text = normalize(chunk)
            for kind, pattern in (("person", PERSON), ("vehicle", VEHICLE)):
                for match in pattern.finditer(text):
                    result.append(
                        {"kind": kind, "value": match.group(), "line": index, "box": line.box}
                    )
                    if len(result) >= 12:
                        return result
    return result


class Check(BaseModel):
    model_config = ConfigDict(extra="forbid")
    kind: Kind
    value: str = Field(min_length=1, max_length=32)
    confirmed: StrictBool
    capture_id: str | None = None


class Registry(Protocol):
    source: str

    def matches(self, kind: Kind, identifier: str) -> bool: ...


class DemoRegistry:
    """仅含虚构编号。没有接入任何真实人员、车辆或布控数据。"""

    source = "synthetic-v1"

    def matches(self, kind: Kind, identifier: str) -> bool:
        return (kind, identifier) in {
            ("person", "P-TEST"),
            ("vehicle", "V-TEST"),
            ("vehicle", "京A12345"),
        }


class RegisterFile(BaseModel):
    model_config = ConfigDict(extra="forbid")
    valid_until: AwareDatetime
    person: list[str] = Field(max_length=20000)
    vehicle: list[str] = Field(max_length=20000)


class LocalRegistry:
    source = "local-list"

    def __init__(self, path: Path):
        self.path = path

    def matches(self, kind: Kind, identifier: str) -> bool:
        # 文件由管理员在仓库之外提供，失效或配置错误时不允许回退到演示名单。
        try:
            root = Path(__file__).resolve().parents[1]
            if not self.path.is_absolute() or self.path.resolve().is_relative_to(root):
                raise ValueError("invalid location")
            with self.path.open("rb") as handle:
                data = handle.read(2_000_001)
            if len(data) > 2_000_000:
                raise ValueError("invalid size")
            items = RegisterFile.model_validate_json(data)
            if items.valid_until <= datetime.now(UTC):
                raise Violation("LIST_EXPIRED", "核验名单已过期", 503)
            for values, pattern in [(items.person, PERSON), (items.vehicle, VEHICLE)]:
                if not all(pattern.fullmatch(normalize(value)) for value in values):
                    raise ValueError("invalid identifiers")
            return identifier in {normalize(item) for item in getattr(items, kind)}
        except (OSError, ValueError, ValidationError) as exc:
            raise Violation("LIST_INVALID", "无法读取有效的本地核验名单", 503) from exc


def registry_from_env() -> Registry:
    name = os.getenv("FIELD_REGISTRY_FILE")
    return LocalRegistry(Path(name)) if name else DemoRegistry()


def compare(req: Check, registry: Registry) -> dict:
    if not req.confirmed:
        raise Violation("CONFIRM_FIRST", "请先核对现场原始编号", 422)
    value = normalize(req.value)
    pattern = PERSON if req.kind == "person" else VEHICLE
    if not pattern.fullmatch(value):
        raise Violation("IDENTIFIER_FORMAT", "请核对编号或车牌格式", 422)
    hit = registry.matches(req.kind, value)
    if type(hit) is not bool:
        raise Violation("REGISTRY_UNAVAILABLE", "核验服务未返回明确结果", 503)
    label = "演示名单" if registry.source == "synthetic-v1" else "本地名单"
    return {
        "kind": req.kind,
        "source": registry.source,
        "status": "pending_review" if hit else "no_match",
        "message": f"{label}命中，须人工复核。不能据此认定身份或采取处置。"
        if hit
        else f"{label}未命中。无法据此排除风险或确认身份。",
    }


# 仅回答工具操作问题，和知识库中的规范问答分开。
GUIDE = {
    "如何保存录像": "在现场记录页点击开始录像，再点停止录像。在本次采集下点击保存录像，关闭页面前检查下载文件。",
    "如何核验车牌": "拍照或导入照片，点击识别并选中候选。对照原件逐字核对，确认授权后提交。名单命中仍需人工复核。",
    "如何核验人员编号": "选择人员编号，输入已获授权的编号或从照片选取候选，核对原件后提交。此功能不做身份认定。",
    "如何拍照": "开启相机并授权，在画面稳定后选择拍照。本次采集下可保存原片。识别只处理选中的静帧。",
}


def guide_answer(question: str) -> str | None:
    return GUIDE.get(question.strip().rstrip("？?"))


def check_question(question: str) -> None:
    """独立的规范查询不能携带现场核验标识。"""
    from agentkit.risk_platform import check_text

    check_text(question)
    normalized = normalize(question)
    if PERSON.search(normalized) or VEHICLE.search(normalized):
        raise Violation("FIELD_IDENTIFIER", "请移除人员编号或车牌后提问", 422)


def find_passages(content: bytes, suffix: str, keywords: str, trace: str):
    """文件只在本次请求内解析。每个关键词都须出现在同一段落中。"""
    from agentkit.common.config import RunConfig
    from agentkit.common.errors import ParseError
    from agentkit.data_platform.parser import parse_document
    from agentkit.risk_platform.documents import check_document, check_parsed

    def terms(text):
        return unicodedata.normalize("NFKC", text).casefold().split()

    check_question(keywords)
    words = terms(keywords)
    if not 1 <= len(words) <= 6 or any(len(w) < 2 or len(w) > 48 for w in words):
        raise Violation(
            "KEYWORDS", "请输入 1 至 6 个关键词，每个词 2 至 48 个字符，用空格分隔。", 422
        )
    check_document(content, suffix)
    config = RunConfig()
    config.trace_id = trace
    try:
        parsed = parse_document("reference" + suffix, config, content=content)
    except ParseError as exc:
        raise Violation(
            "REFERENCE_PARSE", "文件无法解析，请检查文件或使用含文字层的 PDF。", 422
        ) from exc
    check_parsed(parsed)
    if not parsed.text.strip():
        raise Violation("EMPTY_DOCUMENT", "未读到正文，请使用含文字层的 PDF 或 DOCX。", 422)
    results = []
    for index, block in enumerate(parsed.blocks, 1):
        if block.kind != "paragraph":
            continue
        raw = block.text.strip()
        compact = "".join(terms(raw))
        if not all(word in compact for word in words):
            continue
        # 仅展示完整段落。长段回到原件复核，避免截断条件改变含义。
        results.append(
            {
                "page": block.page,
                "block": index,
                "text": raw if len(raw) <= 1000 else None,
            }
        )
        if len(results) == 5:
            break
    return results
