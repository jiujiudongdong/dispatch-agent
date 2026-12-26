"""父子分块：按标题层级切父块，父块内再切子块。

规则（见 docs/TRAE_TASKS.md 第 2 段）：
- 父块 ~ parent_chunk_size token，子块 ~ child_chunk_size token，
  子块间重叠 chunk_overlap token —— 全部来自 RunConfig，禁止写死
- 按标题层级切，不按字数硬切：父块边界对齐标题 / 段落，
  仅当单段或单句超长时，才在句边界内退让为硬切（最后手段）
- 表格整表独立成块（parent_id 为空）
- 异常不吞：先记 trace_id 与原始异常，再抛 ChunkError

输出 Chunk(chunk_id, parent_id, file, clause, text, nums)。
"""

from __future__ import annotations

import re
from dataclasses import dataclass, field
from pathlib import Path

from agentkit.common.config import RunConfig
from agentkit.common.errors import ChunkError
from agentkit.common.trace import TraceLogger
from agentkit.data_platform.parser import ParsedDoc, parse_document

# token 估算：CJK 每字 1 token，英文/数字按词计
_TOKEN_RE = re.compile(r"[\u4e00-\u9fff]|[A-Za-z0-9_]+")
# 句级切分：保留句末标点，换行也视为边界
_SENT_RE = re.compile(r"[^。！？；!?;\n]+[。！？；!?;]?")
# 编号 / 文号：GB/T 19001-2016 这类标准号，3.2.1 这类多级编号
_NUM_PATTERNS = [
    re.compile(r"[A-Z]{1,6}(?:/[A-Z]{1,4})?\s?\d+(?:\.\d+)*(?:[-—]\d{2,4})?"),
    re.compile(r"\d+(?:\.\d+){2,}"),
]


@dataclass
class Chunk:
    """分块结果。parent_id 为空表示父块或独立表格块。"""

    chunk_id: str
    parent_id: str | None
    file: str
    clause: str
    text: str
    nums: list[str] = field(default_factory=list)
    block: int | None = None
    page: int | None = None


@dataclass
class _Item:
    """阅读顺序中的结构单元：一个标题小节，或一张独立表格。"""

    order: int
    clause: str
    text: str
    is_table: bool = False
    block: int | None = None
    page: int | None = None


def count_tokens(text: str) -> int:
    """Token 估算值：CJK 逐字计，英文/数字按词计，标点空白不计。"""
    return len(_TOKEN_RE.findall(text))


def extract_nums(text: str) -> list[str]:
    """抽取文号 / 编号（去重保序）。"""
    found: list[str] = []
    for pat in _NUM_PATTERNS:
        for m in pat.findall(text):
            n = m.strip()
            if n and n not in found:
                found.append(n)
    return found


def _hard_slice(text: str, size: int) -> list[str]:
    """按字符硬切（仅用于单句超长的最后手段）。"""
    return [text[i : i + size] for i in range(0, len(text), size)]


def _pack_sentences(text: str, size: int) -> list[str]:
    """把超长段落按句子聚合到 size token 以内。"""
    out: list[str] = []
    cur = ""
    cur_tokens = 0
    for sent in (s for s in _SENT_RE.findall(text) if s.strip()):
        t = count_tokens(sent)
        if t > size:
            if cur:
                out.append(cur)
                cur, cur_tokens = "", 0
            out.extend(_hard_slice(sent, size))
            continue
        if cur and cur_tokens + t > size:
            out.append(cur)
            cur, cur_tokens = "", 0
        cur += sent
        cur_tokens += t
    if cur:
        out.append(cur)
    return out


def _split_parents(text: str, size: int) -> list[str]:
    """把小节文本切成父块：优先按段落边界，单段超长才按句子切。"""
    if count_tokens(text) <= size:
        return [text]
    out: list[str] = []
    cur: list[str] = []
    cur_tokens = 0
    for para in (p for p in text.split("\n") if p.strip()):
        t = count_tokens(para)
        if t > size:
            if cur:
                out.append("\n".join(cur))
                cur, cur_tokens = [], 0
            out.extend(_pack_sentences(para, size))
            continue
        if cur and cur_tokens + t > size:
            out.append("\n".join(cur))
            cur, cur_tokens = [], 0
        cur.append(para)
        cur_tokens += t
    if cur:
        out.append("\n".join(cur))
    return out


def _overlap_tail(sentences: list[str], overlap: int) -> tuple[list[str], int]:
    """取尾部若干整句作为下一子块的重叠开头。"""
    tail: list[str] = []
    tokens = 0
    for sent in reversed(sentences):
        t = count_tokens(sent)
        if tokens + t > overlap:
            break
        tail.insert(0, sent)
        tokens += t
    return tail, tokens


def _split_children(text: str, size: int, overlap: int) -> list[str]:
    """把父块切成子块：句边界优先，相邻子块共享 overlap token 的尾部。"""
    sentences = [s for s in _SENT_RE.findall(text) if s.strip()]
    children: list[str] = []
    cur: list[str] = []
    cur_tokens = 0

    for sent in sentences:
        t = count_tokens(sent)
        if t > size:
            # 单句超长：冲刷当前子块后按字符硬切（硬切场景不复用重叠，避免整段重复）
            if cur:
                children.append("".join(cur))
                cur, cur_tokens = [], 0
            for piece in _hard_slice(sent, size):
                if cur:
                    children.append("".join(cur))
                cur, cur_tokens = [piece], count_tokens(piece)
            continue
        if cur and cur_tokens + t > size:
            children.append("".join(cur))
            cur, cur_tokens = _overlap_tail(cur, overlap)
        cur.append(sent)
        cur_tokens += t

    if cur:
        children.append("".join(cur))
    return children


def _build_items(doc: ParsedDoc, *, preserve_sources: bool = False) -> list[_Item]:
    """把块序列归并为"标题小节 / 独立表格"两类结构单元。"""
    items: list[_Item] = []
    order = 0
    clause = ""
    buf: list[str] = []
    section_order = -1
    table_cursor = 0

    def flush() -> None:
        nonlocal buf, section_order
        if buf:
            items.append(_Item(order=section_order, clause=clause, text="\n".join(buf)))
            buf = []
            section_order = -1

    for position, block in enumerate(doc.blocks, 1):
        # Numbered cases are independently citable. Never blend adjacent entries.
        if (
            preserve_sources
            and block.kind == "paragraph"
            and re.match(r"^[A-Z]{1,6}[-/]?\d{2,}\b", block.text)
        ):
            flush()
            items.append(_Item(order, clause, block.text, block=position, page=block.page))
            order += 1
            continue
        if block.kind == "heading":
            flush()
            clause = block.text
            section_order = order
            order += 1
            buf = [block.text]
        elif block.kind == "table":
            if section_order < 0:
                section_order = order
                order += 1
            text = block.text
            if table_cursor < len(doc.tables):
                rows = doc.tables[table_cursor].rows
                table_cursor += 1
                row_text = "\n".join(" | ".join(r) for r in rows)
                if row_text:
                    text = f"{block.text}\n{row_text}"
            items.append(
                _Item(
                    order=order,
                    clause=clause,
                    text=text,
                    is_table=True,
                    block=position,
                    page=block.page,
                )
            )
            order += 1
        else:
            if section_order < 0:
                section_order = order
                order += 1
            buf.append(block.text)
    flush()
    return items


def chunk_document(doc: ParsedDoc, config: RunConfig) -> list[Chunk]:
    """把 ParsedDoc 切分为父块 + 子块 + 独立表格块。"""
    logger = TraceLogger(trace_id=config.trace_id, node="chunker")
    try:
        source = doc.meta.get("source")
        file_name = Path(source).name if source else "unknown"
        stem = Path(file_name).stem or "unknown"
        items = sorted(
            _build_items(doc, preserve_sources=config.local_retrieval), key=lambda it: it.order
        )

        chunks: list[Chunk] = []
        parent_idx = 0
        table_idx = 0
        for item in items:
            if item.is_table:
                cid = f"{stem}:t{table_idx}"
                table_idx += 1
                chunks.append(
                    Chunk(
                        chunk_id=cid,
                        parent_id=None,
                        file=file_name,
                        clause=item.clause,
                        block=item.block,
                        page=item.page,
                        text=item.text,
                        nums=extract_nums(item.text),
                    )
                )
                continue
            for parent_text in _split_parents(item.text, config.parent_chunk_size):
                pid = f"{stem}:p{parent_idx}"
                parent_idx += 1
                chunks.append(
                    Chunk(
                        chunk_id=pid,
                        parent_id=None,
                        file=file_name,
                        clause=item.clause,
                        block=item.block,
                        page=item.page,
                        text=parent_text,
                        nums=extract_nums(parent_text),
                    )
                )
                for child_idx, child_text in enumerate(
                    _split_children(parent_text, config.child_chunk_size, config.chunk_overlap)
                ):
                    chunks.append(
                        Chunk(
                            chunk_id=f"{pid}:c{child_idx}",
                            parent_id=pid,
                            file=file_name,
                            clause=item.clause,
                            block=item.block,
                            page=item.page,
                            text=child_text,
                            nums=extract_nums(child_text),
                        )
                    )
    except Exception as exc:  # noqa: BLE001 - 统一转换为业务异常
        logger.error("chunk failed", error=repr(exc))
        raise ChunkError("分块失败", trace_id=logger.trace_id, cause=exc) from exc

    logger.info("chunk done", chunks=len(chunks), parents=parent_idx, tables=table_idx)
    return chunks


def chunk_file(path: str | Path, config: RunConfig) -> list[Chunk]:
    """解析文件并分块（parser + chunker 的组合入口）。"""
    return chunk_document(parse_document(path, config), config)
