"""文档、评测集的格式与目录边界。"""

from __future__ import annotations

import io
from pathlib import Path
from zipfile import BadZipFile, ZipFile

from agentkit.risk_platform import MAX_BYTES, Violation, check_text


def check_document(content: bytes, suffix: str) -> None:
    if suffix == ".pdf":
        if not content.startswith(b"%PDF-"):
            raise Violation("INVALID_PDF", "文件内容与 PDF 格式不符")
        return
    try:
        with ZipFile(io.BytesIO(content)) as archive:
            entries = archive.infolist()
            required = "word/document.xml" if suffix == ".docx" else "xl/workbook.xml"
            if (
                required not in archive.namelist()
                or "[Content_Types].xml" not in archive.namelist()
            ):
                raise Violation("INVALID_OFFICE", "文档格式不正确")
            if len(entries) > 1000 or sum(e.file_size for e in entries) > 50 * 1024 * 1024:
                raise Violation("ARCHIVE_LIMIT", "文档展开后过大", 413)
            if any(
                e.flag_bits & 1 or e.filename.lower().endswith("vbaproject.bin") for e in entries
            ):
                raise Violation("UNSUPPORTED_OFFICE", "不接收加密或带宏的文档")
    except BadZipFile as exc:
        raise Violation("INVALID_OFFICE", "文档格式不正确") from exc


def check_parsed(doc) -> None:
    check_text(doc.text)
    for table in doc.tables:
        for row in table.rows:
            check_text(" ".join(row))


def case_file(raw: str, directory: Path) -> Path:
    root = directory.resolve()
    path = Path(raw)
    if not path.is_absolute() and path.parts[:2] == ("data", "eval"):
        path = Path(*path.parts[2:])
    if ".." in path.parts or path.suffix.lower() not in {".json", ".xlsx"}:
        raise Violation("CASES_PATH", "仅允许评测目录内的 JSON / XLSX", 422)
    path = (root / path).resolve()
    if not path.is_relative_to(root):
        raise Violation("CASES_PATH", "仅允许评测目录内的 JSON / XLSX", 422)
    if not path.is_file():
        raise Violation("MISSING_CASES", "用例文件不存在", 422)
    if path.stat().st_size > MAX_BYTES:
        raise Violation("CASES_SIZE", "评测文件过大", 413)
    if path.suffix.lower() == ".xlsx":
        check_document(path.read_bytes(), ".xlsx")
    return path
