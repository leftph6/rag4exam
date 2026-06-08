"""结构感知切片：优先按算子/标题切分，再按长度细分。"""
from __future__ import annotations

import re
import uuid
from dataclasses import dataclass, field

from config import (
    CHUNK_OVERLAP,
    CHUNK_SIZE,
    MAX_CHUNK_SIZE,
    MIN_CHUNK_SIZE,
    OPERATOR_TOPICS,
)
from document_loader import RawDocument


@dataclass
class Chunk:
    """切片单元。"""

    id: str
    text: str
    source_path: str
    source_type: str
    section_title: str = ""
    operator_id: str = ""
    topic: str = ""
    chunk_index: int = 0
    parent_context: str = ""
    metadata: dict = field(default_factory=dict)


# 标题/算子边界
_HEADING_RE = re.compile(
    r"(?m)^(?:#{1,4}\s+.+|【算子\s+O\d+[^】]*】.+)$"
)
_OPERATOR_RE = re.compile(r"\bO(\d{1,2})\b")
_OPERATOR_HEADER_RE = re.compile(
    r"(?:^#{1,4}\s+.*?(O\d{1,2})|【算子\s+(O\d{1,2})[^】]*】)"
)


def chunk_documents(docs: list[RawDocument]) -> list[Chunk]:
    """将全部文档切为检索块。"""
    all_chunks: list[Chunk] = []
    for doc in docs:
        sections = _split_by_structure(doc.text)
        doc_chunks: list[Chunk] = []
        for section_title, body, operator_id in sections:
            pieces = _split_by_length(body, CHUNK_SIZE, CHUNK_OVERLAP)
            for idx, piece in enumerate(pieces):
                op = operator_id or _detect_operator(section_title, piece)
                topic = OPERATOR_TOPICS.get(op, "")
                doc_chunks.append(
                    Chunk(
                        id=str(uuid.uuid4()),
                        text=piece.strip(),
                        source_path=doc.source_path,
                        source_type=doc.source_type,
                        section_title=section_title,
                        operator_id=op,
                        topic=topic,
                        chunk_index=idx,
                        parent_context=section_title,
                        metadata={
                            "title": doc.title,
                            **doc.extra_meta,
                        },
                    )
                )
        doc_chunks = _merge_tiny_chunks(doc_chunks)
        all_chunks.extend(doc_chunks)
    return all_chunks


def _split_by_structure(text: str) -> list[tuple[str, str, str]]:
    """按 Markdown/LaTeX 标题或算子标记切段。"""
    lines = text.splitlines()
    sections: list[tuple[str, str, str]] = []
    current_title = "文档开头"
    current_op = ""
    buffer: list[str] = []

    def flush():
        nonlocal buffer, current_title, current_op
        body = "\n".join(buffer).strip()
        if body:
            sections.append((current_title, body, current_op))
        buffer = []

    for line in lines:
        stripped = line.strip()
        is_heading = bool(re.match(r"^#{1,4}\s+", stripped))
        is_op_line = "【算子 O" in stripped or re.match(r"^###\s+O\d+", stripped)

        if is_heading or is_op_line:
            flush()
            current_title = stripped.lstrip("#").strip()
            m = _OPERATOR_HEADER_RE.search(stripped)
            current_op = ""
            if m:
                current_op = m.group(1) or m.group(2) or ""
                if current_op and not current_op.startswith("O"):
                    current_op = f"O{current_op}"
            buffer.append(line)
        else:
            buffer.append(line)

    flush()

    if not sections:
        return [("全文", text.strip(), _detect_operator("", text))]
    return sections


def _split_by_length(text: str, chunk_size: int, overlap: int) -> list[str]:
    if len(text) <= MAX_CHUNK_SIZE:
        return [text]

    # 优先在段落边界切
    paragraphs = re.split(r"\n{2,}", text)
    chunks: list[str] = []
    current = ""

    for para in paragraphs:
        para = para.strip()
        if not para:
            continue
        candidate = f"{current}\n\n{para}".strip() if current else para
        if len(candidate) <= chunk_size:
            current = candidate
        else:
            if current:
                chunks.append(current)
            if len(para) <= chunk_size:
                current = para
            else:
                chunks.extend(_hard_split(para, chunk_size, overlap))
                current = ""
    if current:
        chunks.append(current)

    # 重叠拼接
    if overlap > 0 and len(chunks) > 1:
        overlapped: list[str] = []
        for i, chunk in enumerate(chunks):
            if i > 0:
                prev_tail = chunks[i - 1][-overlap:]
                chunk = f"{prev_tail}\n...\n{chunk}"
            overlapped.append(chunk)
        return overlapped
    return chunks


def _hard_split(text: str, size: int, overlap: int) -> list[str]:
    chunks = []
    start = 0
    while start < len(text):
        end = min(start + size, len(text))
        chunks.append(text[start:end])
        if end >= len(text):
            break
        start = end - overlap
    return chunks


def _merge_tiny_chunks(chunks: list[Chunk]) -> list[Chunk]:
    if not chunks:
        return chunks
    merged: list[Chunk] = []
    carry: Chunk | None = None
    for ch in chunks:
        if len(ch.text) < MIN_CHUNK_SIZE:
            if carry is None:
                carry = ch
            else:
                carry.text = f"{carry.text}\n\n{ch.text}"
                carry.chunk_index = min(carry.chunk_index, ch.chunk_index)
            continue
        if carry is not None:
            if len(carry.text) < MIN_CHUNK_SIZE:
                ch.text = f"{carry.text}\n\n{ch.text}"
                carry = None
            else:
                merged.append(carry)
                carry = None
        merged.append(ch)
    if carry is not None:
        if merged:
            merged[-1].text = f"{merged[-1].text}\n\n{carry.text}"
        else:
            merged.append(carry)
    return merged


def _detect_operator(title: str, body: str) -> str:
    for text in (title, body[:200]):
        m = re.search(r"\b(O\d{1,2})\b", text)
        if m:
            return m.group(1)
    return ""
