"""文档解析：PDF / DOCX -> ParsedDoc(text, blocks, tables, meta)。

职责：
- 去页眉页脚（跨页重复的边缘行）、去空白页、去水印行
- 表格单独抽取，并为每张表生成一行自然语言摘要
- 异常不吞：先记 trace_id 与原始异常，再抛业务化异常 ParseError

约定（见 docs/CONVENTIONS.md）：
- 所有入口方法接受 RunConfig，禁止在函数体内写死检索参数
- 解析核心与文件 IO 分离：parse_pages() 不依赖真实 PDF，便于单元测试
"""

from __future__ import annotations

import re
from dataclasses import dataclass, field
from io import BytesIO
from pathlib import Path
from typing import Any

from agentkit.common.config import RunConfig
from agentkit.common.errors import ParseError
from agentkit.common.trace import TraceLogger

# 水印样短行（整行匹配）
_WATERMARK_PATTERNS = [
    re.compile(r"^\s*(内部资料|仅供参考|禁止外传|严禁复制|机密|绝密|秘密)\s*$"),
    re.compile(r"^\s*(confidential|internal use only|for internal use|draft)\s*$", re.IGNORECASE),
]

# 标题行：第X章/节/条/款、1.2.3 编号、附件/附录
_HEADING_RE = re.compile(
    r"^\s*("
    r"第[一二三四五六七八九十百千0-9]+[章节条款部分]"
    r"|[0-9]+(\.[0-9]+){0,3}[、\.\s]"
    r"|附[件录]\s*[A-Za-z0-9一二三四五六七八九十]*"
    r")"
)

# 表格行：两列及以上，用 2 个以上连续空格分列
_CELL_SPLIT_RE = re.compile(r"\s{2,}")
_CJK_RE = re.compile(r"[\u4e00-\u9fff]")

# 页眉页脚判定：出现在至少 60% 页面边缘，且长度不超过 40 字符
_MARGINAL_RATIO = 0.6
_MARGINAL_MAX_LEN = 40


@dataclass
class Block:
    """阅读顺序中的一段内容：标题 / 段落 / 表格摘要。"""

    kind: str  # heading | paragraph | table
    text: str
    page: int | None = None
    level: int | None = None


@dataclass
class Table:
    """独立抽取的表格。"""

    rows: list[list[str]]
    page: int | None = None
    summary: str = ""


@dataclass
class PageText:
    """PDF 单页原始文本，供 parse_pages() 消费。"""

    page_no: int
    lines: list[str]


@dataclass
class ParsedDoc:
    """解析产物：全文文本 + 有序块 + 独立表格 + 元信息。"""

    text: str
    blocks: list[Block]
    tables: list[Table]
    meta: dict[str, Any] = field(default_factory=dict)


def _strip_line(line: str) -> str:
    return line.replace("\u3000", " ").strip()


def _is_watermark(line: str) -> bool:
    return any(p.match(line) for p in _WATERMARK_PATTERNS)


def _normalize_repeat(line: str) -> str:
    """把页码等数字归一化，用于跨页重复行比对。"""
    return re.sub(r"\d+", "#", _strip_line(line))


def _find_marginal_lines(pages: list[PageText]) -> set[str]:
    """跨页重复出现在页面首尾的行，视为页眉页脚。"""
    if len(pages) < 2:
        return set()
    counts: dict[str, int] = {}
    for page in pages:
        lines = [ln for ln in (_strip_line(x) for x in page.lines) if ln]
        edges = lines[:2] + lines[-2:]
        for key in {_normalize_repeat(x) for x in edges}:
            counts[key] = counts.get(key, 0) + 1
    threshold = max(2, int(len(pages) * _MARGINAL_RATIO))
    return {k for k, c in counts.items() if c >= threshold and len(k) <= _MARGINAL_MAX_LEN}


def _clean_page(page: PageText, marginal: set[str]) -> tuple[list[str], int]:
    """清理单页：去空行、水印、页眉页脚。返回 (保留行, 丢弃行数)。"""
    kept: list[str] = []
    dropped = 0
    for raw in page.lines:
        line = _strip_line(raw)
        if not line:
            continue
        if _is_watermark(line) or _normalize_repeat(line) in marginal:
            dropped += 1
            continue
        kept.append(line)
    return kept, dropped


def _heading_level(line: str) -> int | None:
    """识别标题并返回层级；非标题返回 None。"""
    m = _HEADING_RE.match(line)
    if not m:
        return None
    token = m.group(1).strip()
    if token.startswith("第") and token[-1] in "章节条款":
        return {"章": 1, "节": 2, "条": 3, "款": 4}[token[-1]]
    if token[0].isdigit():
        # Wrapped quantities (e.g. "512 MB。" or "30 秒后重试。") and
        # ordinary prose must not detach a limit from its preceding condition.
        if re.match(
            r"^\s*\d+(?:\.\d+)?\s+(?:[KMGT]?i?[Bb](?:/s)?\b|[毫微]?秒|分钟|小时|[个台次天年月日项条张份页人行段]|[%％])",
            line,
        ) or (token.isdecimal() and re.search(r"[。！？；]", line)):
            return None
        core = token.rstrip("、. ")
        return core.count(".") + 1
    return 2  # 附件 / 附录


def _split_cells(line: str) -> list[str]:
    return [c.strip() for c in _CELL_SPLIT_RE.split(line.strip()) if c.strip()]


def _join_lines(lines: list[str]) -> str:
    """拼接被硬换行拆开的段落；中文之间不加空格。"""
    out = lines[0]
    for nxt in lines[1:]:
        if _CJK_RE.search(out[-1:]) and _CJK_RE.search(nxt[:1]):
            out += nxt
        else:
            out += " " + nxt
    return out


def _table_summary(rows: list[list[str]], page: int | None) -> str:
    n_rows = len(rows)
    n_cols = max(len(r) for r in rows)
    where = f"第{page}页" if page is not None else "文档内"
    header = "、".join(rows[0])
    return f"表格（{where}）：共 {n_rows} 行 × {n_cols} 列，表头为 {header}。"


def _build_blocks(
    lines: list[str],
    page_no: int | None,
    blocks: list[Block],
    tables: list[Table],
) -> None:
    """把单页文本行转换为块序列（表格聚簇、标题、段落合并）。"""
    i = 0
    n = len(lines)
    while i < n:
        cells = _split_cells(lines[i])
        if len(cells) >= 2:
            # 连续、列数相近的表格行聚成一张表
            rows = [cells]
            j = i + 1
            while j < n:
                nxt = _split_cells(lines[j])
                if len(nxt) >= 2 and abs(len(nxt) - len(rows[-1])) <= 1:
                    rows.append(nxt)
                    j += 1
                else:
                    break
            if len(rows) >= 2:
                table = Table(rows=rows, page=page_no, summary=_table_summary(rows, page_no))
                tables.append(table)
                blocks.append(Block(kind="table", text=table.summary, page=page_no))
                i = j
                continue
        level = _heading_level(lines[i])
        if level is not None:
            blocks.append(Block(kind="heading", text=lines[i], page=page_no, level=level))
            i += 1
            continue
        # 连续普通行合并为一个段落
        buf = [lines[i]]
        j = i + 1
        while j < n and len(_split_cells(lines[j])) < 2 and _heading_level(lines[j]) is None:
            buf.append(lines[j])
            j += 1
        blocks.append(Block(kind="paragraph", text=_join_lines(buf), page=page_no))
        i = j


def parse_pages(
    pages: list[PageText],
    config: RunConfig,
    meta: dict[str, Any] | None = None,
) -> ParsedDoc:
    """分页文本的核心解析流程（不依赖真实 PDF，供单元测试直接调用）。"""
    logger = TraceLogger(trace_id=config.trace_id, node="parser")
    marginal = _find_marginal_lines(pages)
    blocks: list[Block] = []
    tables: list[Table] = []
    blank_pages = 0
    dropped_lines = 0

    for page in pages:
        cleaned, dropped = _clean_page(page, marginal)
        dropped_lines += dropped
        if not cleaned:
            blank_pages += 1
            continue
        _build_blocks(cleaned, page.page_no, blocks, tables)

    result_meta: dict[str, Any] = {
        "page_count": len(pages),
        "blank_pages": blank_pages,
        "dropped_lines": dropped_lines,
        "block_count": len(blocks),
        "table_count": len(tables),
    }
    if meta:
        result_meta.update(meta)

    doc = ParsedDoc(
        text="\n".join(b.text for b in blocks),
        blocks=blocks,
        tables=tables,
        meta=result_meta,
    )
    logger.info(
        "parse done",
        pages=len(pages),
        blocks=len(blocks),
        tables=len(tables),
        blank_pages=blank_pages,
    )
    return doc


def parse_pdf(path: str | Path, config: RunConfig, *, content: bytes | None = None) -> ParsedDoc:
    """解析 PDF 文件。"""
    from pypdf import PdfReader

    p = Path(path)
    logger = TraceLogger(trace_id=config.trace_id, node="parser.pdf")
    if content is None and not p.exists():
        err = FileNotFoundError(str(p))
        logger.error("pdf not found", path=str(p), error=repr(err))
        raise ParseError(f"文件不存在: {p}", trace_id=logger.trace_id, cause=err) from err
    try:
        reader = PdfReader(BytesIO(content) if content is not None else str(p))
        pages = [
            PageText(page_no=idx, lines=(page.extract_text() or "").splitlines())
            for idx, page in enumerate(reader.pages, start=1)
        ]
    except Exception as exc:  # noqa: BLE001 - 统一转换为业务异常
        logger.error("pdf extract failed", path=str(p), error=repr(exc))
        raise ParseError(f"PDF 解析失败: {p.name}", trace_id=logger.trace_id, cause=exc) from exc
    doc = parse_pages(pages, config, meta={"source": str(p), "format": "pdf"})
    return doc


def _iter_docx_items(document: Any):
    """按正文顺序产出 Paragraph / Table（python-docx 不直接提供）。"""
    from docx.table import Table as DocxTable
    from docx.text.paragraph import Paragraph

    for child in document.element.body.iterchildren():
        tag = child.tag.rsplit("}", 1)[-1]
        if tag == "p":
            yield Paragraph(child, document)
        elif tag == "tbl":
            yield DocxTable(child, document)


def _docx_style_level(paragraph: Any) -> int | None:
    """从段落样式中解析标题层级（Heading 1 / 标题 1）。"""
    try:
        name = paragraph.style.name or ""
    except Exception:  # noqa: BLE001 - 样式缺失时按正文处理
        return None
    m = re.search(r"(?:heading|标题)\s*(\d+)", name, re.IGNORECASE)
    return int(m.group(1)) if m else None


def parse_docx(path: str | Path, config: RunConfig, *, content: bytes | None = None) -> ParsedDoc:
    """解析 DOCX 文件（按正文阅读顺序处理段落与表格）。"""
    from docx import Document

    p = Path(path)
    logger = TraceLogger(trace_id=config.trace_id, node="parser.docx")
    if content is None and not p.exists():
        err = FileNotFoundError(str(p))
        logger.error("docx not found", path=str(p), error=repr(err))
        raise ParseError(f"文件不存在: {p}", trace_id=logger.trace_id, cause=err) from err
    try:
        document = Document(BytesIO(content) if content is not None else str(p))
        blocks: list[Block] = []
        tables: list[Table] = []
        dropped = 0
        for item in _iter_docx_items(document):
            if hasattr(item, "rows"):
                rows = [[c.text.strip() for c in row.cells] for row in item.rows]
                rows = [r for r in rows if any(r)]
                if not rows:
                    continue
                table = Table(rows=rows, page=None, summary=_table_summary(rows, None))
                tables.append(table)
                blocks.append(Block(kind="table", text=table.summary))
                continue
            text = _strip_line(item.text or "")
            if not text:
                continue
            if _is_watermark(text):
                dropped += 1
                continue
            level = _docx_style_level(item)
            if level is None:
                level = _heading_level(text)
            if level is not None:
                blocks.append(Block(kind="heading", text=text, level=level))
            else:
                blocks.append(Block(kind="paragraph", text=text))
    except Exception as exc:  # noqa: BLE001 - 统一转换为业务异常
        logger.error("docx parse failed", path=str(p), error=repr(exc))
        raise ParseError(f"DOCX 解析失败: {p.name}", trace_id=logger.trace_id, cause=exc) from exc

    meta = {
        "source": str(p),
        "format": "docx",
        "block_count": len(blocks),
        "table_count": len(tables),
        "dropped_lines": dropped,
    }
    doc = ParsedDoc(
        text="\n".join(b.text for b in blocks),
        blocks=blocks,
        tables=tables,
        meta=meta,
    )
    logger.info("parse done", blocks=len(blocks), tables=len(tables))
    return doc


def parse_document(
    path: str | Path, config: RunConfig, *, content: bytes | None = None
) -> ParsedDoc:
    """按扩展名分发解析器。"""
    suffix = Path(path).suffix.lower()
    if suffix == ".pdf":
        return parse_pdf(path, config, content=content)
    if suffix == ".docx":
        return parse_docx(path, config, content=content)
    if suffix == ".doc":
        logger = TraceLogger(trace_id=config.trace_id, node="parser")
        err = ValueError(f"unsupported suffix: {suffix}")
        logger.error("unsupported doc format", path=str(path), error=repr(err))
        raise ParseError(
            f"暂不支持 .doc，请先另存为 .docx: {Path(path).name}",
            trace_id=logger.trace_id,
            cause=err,
        )
    logger = TraceLogger(trace_id=config.trace_id, node="parser")
    err = ValueError(f"unsupported suffix: {suffix}")
    logger.error("unsupported file type", path=str(path), error=repr(err))
    raise ParseError(
        f"不支持的文件类型: {suffix or '(无扩展名)'}",
        trace_id=logger.trace_id,
        cause=err,
    )
