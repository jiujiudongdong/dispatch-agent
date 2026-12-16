"""cases 单元测试：JSON / Excel 导入、字段校验、分类统计。"""

from __future__ import annotations

import json
import time

import pytest

from agentkit.common.config import RunConfig
from agentkit.common.errors import EvalCaseError
from agentkit.eval_platform.cases import (
    EvalCase,
    category_stats,
    load_cases,
    load_cases_from_excel,
    load_cases_from_json,
)


def _retry(fn, *args, attempts: int = 5):
    """本机安全代理会间歇性拦截文件读取，读失败时短暂重试。"""
    last: Exception | None = None
    for _ in range(attempts):
        try:
            return fn(*args)
        except EvalCaseError as exc:
            last = exc
            time.sleep(0.2)
    assert last is not None
    raise last


def _write_json(tmp_path, data) -> str:
    path = tmp_path / "cases.json"
    path.write_text(json.dumps(data, ensure_ascii=False), encoding="utf-8")
    return str(path)


def test_load_json_array(tmp_path):
    path = _write_json(
        tmp_path,
        [
            {
                "case_id": "c1",
                "category": "基础",
                "question": "示例问题一？",
                "expected_sources": ["GB/T 19001-2016"],
                "should_refuse": False,
            },
            {
                "case_id": "c2",
                "category": "边界",
                "question": "无法回答的示例问题？",
                "should_refuse": "是",
            },
        ],
    )
    cases = load_cases_from_json(path)
    assert len(cases) == 2
    assert cases[0].expected_sources == ["GB/T 19001-2016"]
    assert cases[1].should_refuse is True
    assert cases[1].expected_sources == []


def test_load_json_wrapped_object(tmp_path):
    path = _write_json(
        tmp_path,
        {"cases": [{"case_id": "c1", "category": "基础", "question": "示例问题？"}]},
    )
    assert len(load_cases_from_json(path)) == 1


def test_sources_string_separators(tmp_path):
    path = _write_json(
        tmp_path,
        [
            {
                "case_id": "c1",
                "category": "基础",
                "question": "示例问题？",
                "expected_sources": "a.docx; b.docx、c.docx",
            }
        ],
    )
    case = load_cases_from_json(path)[0]
    assert case.expected_sources == ["a.docx", "b.docx", "c.docx"]


def test_missing_required_fields_raises(tmp_path):
    path = _write_json(tmp_path, [{"case_id": "c1", "question": "缺 category"}])
    with pytest.raises(EvalCaseError):
        load_cases_from_json(path)


def test_duplicate_case_id_raises(tmp_path):
    path = _write_json(
        tmp_path,
        [
            {"case_id": "c1", "category": "a", "question": "q1"},
            {"case_id": "c1", "category": "a", "question": "q2"},
        ],
    )
    with pytest.raises(EvalCaseError):
        load_cases_from_json(path)


def test_unsupported_suffix_raises(tmp_path):
    path = tmp_path / "cases.txt"
    path.write_text("x", encoding="utf-8")
    with pytest.raises(EvalCaseError):
        load_cases(path, RunConfig())


def test_missing_file_raises_and_carries_trace_id(tmp_path):
    cfg = RunConfig(trace_id="trace-case-001")
    with pytest.raises(EvalCaseError) as ei:
        load_cases(tmp_path / "missing.json", cfg)
    assert ei.value.trace_id == "trace-case-001"


def test_load_excel(tmp_path):
    from openpyxl import Workbook

    workbook = Workbook()
    sheet = workbook.active
    sheet.append(["case_id", "category", "question", "expected_sources", "should_refuse"])
    sheet.append(["c1", "基础", "示例问题一？", "a.docx;b.docx", "false"])
    sheet.append(["c2", "边界", "示例问题二？", "", "true"])
    sheet.append([None, None, None, None, None])
    path = tmp_path / "cases.xlsx"
    workbook.save(str(path))

    cases = _retry(load_cases_from_excel, path)
    assert len(cases) == 2
    assert cases[0].expected_sources == ["a.docx", "b.docx"]
    assert cases[1].should_refuse is True


def test_category_stats():
    cases = [
        EvalCase("c1", "基础", "q1"),
        EvalCase("c2", "基础", "q2"),
        EvalCase("c3", "边界", "q3"),
    ]
    assert category_stats(cases) == {"基础": 2, "边界": 1}
