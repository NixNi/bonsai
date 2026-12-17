"""Dictionary-free, Unicode-aware segmentation of raw LLM reasoning traces."""

from __future__ import annotations

import re

_PARAGRAPH_SPLIT_RE = re.compile(r"\n\s*\n+")
_LIST_ITEM_LINE_RE = re.compile(r"^\s*(?:[-*•–—]|(?:\d+[.)、])|（\d+）)\s*")
_SENTENCE_BOUNDARY_RE = re.compile(
    r"(?:(?<=[.!?…])\s+(?=(?:[A-ZА-ЯЁ0-9«\"'(\[—–\-\u3400-\u9fff]|$))"
    r"|(?<=[。！？])\s*(?=[^\s。！？»”’」』）\])]))"
)
_ABBREVIATION_END_RE = re.compile(
    r"(?:^|[\s(])(?:"
    r"e\.g|i\.e|vs|etc|cf|al|Dr|Mr|Mrs|Ms|Prof|Inc|Ltd|Fig|Eq|No|St"
    r"|т\.д|т\.п|т\.е|т\.к|т\.о|др|напр|пр|см|рис|табл|гг|вв|стр|гл|ср"
    r")\.$",
    re.IGNORECASE,
)
_DECIMAL_OR_VERSION_SPLIT_RE = re.compile(r"\d\.$")


def _split_paragraph_sentences(paragraph: str) -> list[str]:
    """Split a continuous paragraph into sentences without cutting decimals or abbreviations."""
    collapsed = " ".join(part.strip() for part in paragraph.splitlines() if part.strip())
    if not collapsed:
        return []

    raw_parts = _SENTENCE_BOUNDARY_RE.split(collapsed)
    merged: list[str] = []
    for part in raw_parts:
        chunk = part.strip()
        if not chunk:
            continue
        if merged and (
            _ABBREVIATION_END_RE.search(merged[-1])
            or _DECIMAL_OR_VERSION_SPLIT_RE.search(merged[-1])
        ):
            merged[-1] = f"{merged[-1]} {chunk}"
        else:
            merged.append(chunk)
    return merged


def split_trace_text(text: str) -> list[str]:
    """Split a raw reasoning trace string into ordered step strings.

    Handles blank-line paragraphs, bulleted/numbered step lines, and sentence
    boundaries across Latin and Cyrillic text without relying on keyword lists.
    """
    if not text or not text.strip():
        return []

    normalized = text.replace("\r\n", "\n").replace("\r", "\n").strip()
    paragraphs = _PARAGRAPH_SPLIT_RE.split(normalized)

    steps: list[str] = []
    for paragraph in paragraphs:
        lines = [line.strip() for line in paragraph.splitlines() if line.strip()]
        if not lines:
            continue

        # Flush buffered prose lines as sentences while keeping list/bullet lines intact.
        prose_buffer: list[str] = []
        for line in lines:
            if _LIST_ITEM_LINE_RE.match(line):
                if prose_buffer:
                    steps.extend(_split_paragraph_sentences(" ".join(prose_buffer)))
                    prose_buffer.clear()
                cleaned_item = _LIST_ITEM_LINE_RE.sub("", line, count=1).strip()
                if cleaned_item:
                    steps.append(cleaned_item)
            else:
                prose_buffer.append(line)

        if prose_buffer:
            steps.extend(_split_paragraph_sentences(" ".join(prose_buffer)))

    return [step for step in steps if step]
