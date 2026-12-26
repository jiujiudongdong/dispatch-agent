"""评测用例管理：从 JSON / Excel 导入，支持分类统计。

字段（与 docs/metrics.md 一致）：
- case_id            用例唯一编号
- category           分类（用于分类指标）
- question           问题
- expected_answer    期望答案（可选，用于人工核对/LLM 判定）
- expected_sources   期望来源列表（doc_id / 文件名 / 编号）
- should_refuse      是否应拒答
"""

from __future__ import annotations

import json
from dataclasses import dataclass, field
from pathlib import Path

from agentkit.common.config import RunConfig
from agentkit.common.errors import EvalCaseError
from agentkit.common.trace import TraceLogger

_TRUTHY = {"1", "true", "yes", "y", "是"}


@dataclass
class EvalCase:
    """单条评测用例。"""

    case_id: str
    category: str
    question: str
    expected_answer: str | None = None
    expected_sources: list[str] = field(default_factory=list)
    should_refuse: bool = False
    source_groups: list[list[str]] = field(default_factory=list)


def _parse_sources(value) -> list[str]:
    """expected_sources 支持 list 或分隔字符串（逗号/分号/顿号）。"""
    if value is None:
        return []
    if isinstance(value, list):
        return [str(v).strip() for v in value if str(v).strip()]
    text = str(value)
    for sep in (";", "；", "、", ","):
        text = text.replace(sep, "\n")
    return [part.strip() for part in text.splitlines() if part.strip()]


def _parse_bool(value) -> bool:
    if isinstance(value, bool):
        return value
    if value is None:
        return False
    return str(value).strip().lower() in _TRUTHY


def _parse_groups(value) -> list[list[str]]:
    if value is None:
        return []
    if isinstance(value, str):
        try:
            value = json.loads(value)
        except ValueError as exc:
            raise EvalCaseError("source_groups 必须是 JSON 数组", cause=exc) from exc
    if not isinstance(value, list) or any(
        not isinstance(g, list) or not g or any(not isinstance(s, str) or not s.strip() for s in g)
        for g in value
    ):
        raise EvalCaseError("source_groups 必须由非空来源组组成")
    return [list(dict.fromkeys(s.strip() for s in g)) for g in value]


def _to_case(raw: dict) -> EvalCase:
    missing = [k for k in ("case_id", "category", "question") if not raw.get(k)]
    if missing:
        raise EvalCaseError(f"用例缺少必填字段: {', '.join(missing)}")
    return EvalCase(
        case_id=str(raw["case_id"]).strip(),
        category=str(raw["category"]).strip(),
        question=str(raw["question"]).strip(),
        expected_answer=(
            str(raw["expected_answer"]).strip() if raw.get("expected_answer") else None
        ),
        expected_sources=_parse_sources(raw.get("expected_sources")),
        source_groups=_parse_groups(raw.get("source_groups")),
        should_refuse=_parse_bool(raw.get("should_refuse")),
    )


def _check_unique(cases: list[EvalCase]) -> None:
    seen: set[str] = set()
    for case in cases:
        if case.case_id in seen:
            raise EvalCaseError(f"case_id 重复: {case.case_id}")
        seen.add(case.case_id)


def load_cases_from_json(path: str | Path) -> list[EvalCase]:
    """从 JSON 导入（支持顶层数组或 {"cases": [...]}）。"""
    p = Path(path)
    if not p.exists():
        raise EvalCaseError(f"用例文件不存在: {p}")
    try:
        data = json.loads(p.read_text(encoding="utf-8"))
    except json.JSONDecodeError as exc:
        raise EvalCaseError(f"用例文件 JSON 解析失败: {p.name}", cause=exc) from exc
    if isinstance(data, dict):
        data = data.get("cases", [])
    if not isinstance(data, list):
        raise EvalCaseError("用例 JSON 顶层必须是数组或含 cases 数组的对象")
    cases = [_to_case(item) for item in data]
    _check_unique(cases)
    return cases


def load_cases_from_excel(path: str | Path) -> list[EvalCase]:
    """从 Excel（.xlsx）第一个工作表导入，首行为表头。"""
    from openpyxl import load_workbook

    p = Path(path)
    if not p.exists():
        raise EvalCaseError(f"用例文件不存在: {p}")
    try:
        workbook = load_workbook(str(p), read_only=True, data_only=True)
    except Exception as exc:  # noqa: BLE001 - 统一转换为业务异常
        raise EvalCaseError(f"Excel 打开失败: {p.name}", cause=exc) from exc

    try:
        sheet = workbook.active
        rows = sheet.iter_rows(values_only=True)
        header = next(rows, None)
        if not header:
            raise EvalCaseError(f"Excel 为空: {p.name}")
        columns = [str(h).strip().lower() if h is not None else "" for h in header]
        cases: list[EvalCase] = []
        for row in rows:
            if row is None or all(v is None or str(v).strip() == "" for v in row):
                continue
            raw = {columns[i]: row[i] for i in range(min(len(columns), len(row))) if columns[i]}
            cases.append(_to_case(raw))
        _check_unique(cases)
        return cases
    finally:
        workbook.close()


def load_cases(path: str | Path, config: RunConfig | None = None) -> list[EvalCase]:
    """按扩展名分发导入器。"""
    logger = TraceLogger(trace_id=config.trace_id if config else None, node="cases")
    suffix = Path(path).suffix.lower()
    try:
        if suffix == ".json":
            cases = load_cases_from_json(path)
        elif suffix in (".xlsx", ".xlsm"):
            cases = load_cases_from_excel(path)
        else:
            raise EvalCaseError(f"不支持的用例文件类型: {suffix or '(无扩展名)'}")
    except EvalCaseError as exc:
        if exc.trace_id is None:
            exc.trace_id = logger.trace_id
        logger.error("load cases failed", path=str(path), error=exc.message)
        raise
    logger.info("cases loaded", path=str(path), count=len(cases))
    return cases


def category_stats(cases: list[EvalCase]) -> dict[str, int]:
    """按 category 统计用例数（键按字母序）。"""
    stats: dict[str, int] = {}
    for case in cases:
        stats[case.category] = stats.get(case.category, 0) + 1
    return dict(sorted(stats.items()))
