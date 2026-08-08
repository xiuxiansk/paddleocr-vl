"""Conservative merging of table fragments split at document page boundaries."""

from __future__ import annotations

import html
import re
from typing import Any


CROSS_PAGE_MERGER_VERSION = "2"
_HTML_TABLE = re.compile(r"<table\b[^>]*>.*?</table\s*>", re.IGNORECASE | re.DOTALL)
_HTML_ROW = re.compile(r"<tr\b[^>]*>.*?</tr\s*>", re.IGNORECASE | re.DOTALL)
_HTML_CELL = re.compile(r"<t[dh]\b([^>]*)>(.*?)</t[dh]\s*>", re.IGNORECASE | re.DOTALL)
_COLSPAN = re.compile(r"\bcolspan\s*=\s*[\"']?(\d+)", re.IGNORECASE)
_GFM_SEPARATOR = re.compile(r"^\s*\|?(?:\s*:?-{3,}:?\s*\|)+\s*:?-{3,}:?\s*\|?\s*$")
_CONTINUATION_LABEL = re.compile(r"表\s*\d+\s*[（(]\s*续\s*[）)]")
_REPEATED_HEADER = re.compile(r"GJB\s*8118\s*[-‐–—]?\s*2013", re.IGNORECASE)


def _cell_count(row: str) -> int:
    count = 0
    for attrs, _ in _HTML_CELL.findall(row):
        match = _COLSPAN.search(attrs)
        count += int(match.group(1)) if match else 1
    return count


def _cell_signature(row: str) -> tuple[str, ...]:
    values: list[str] = []
    for _, content in _HTML_CELL.findall(row):
        text = re.sub(r"<br\s*/?>", "\n", content, flags=re.IGNORECASE)
        text = re.sub(r"<[^>]+>", "", text)
        values.append(re.sub(r"\s+", " ", html.unescape(text)).strip())
    return tuple(values)


def _merge_html_tables(previous: str, following: str) -> tuple[str, bool]:
    previous_rows = _HTML_ROW.findall(previous)
    following_rows = _HTML_ROW.findall(following)
    if not previous_rows or not following_rows:
        return previous, False
    if max(map(_cell_count, previous_rows)) != max(map(_cell_count, following_rows)):
        return previous, False

    rows = following_rows
    if _cell_signature(previous_rows[0]) == _cell_signature(following_rows[0]):
        rows = following_rows[1:]
    closing = re.search(r"</table\s*>\s*$", previous, flags=re.IGNORECASE)
    if closing is None:
        return previous, False
    merged = previous[: closing.start()] + "".join(rows) + previous[closing.start() :]
    return merged, bool(rows) or _cell_signature(previous_rows[0]) == _cell_signature(following_rows[0])


def _boundary_html(text: str, first: bool) -> tuple[str, str, str] | None:
    matches = list(_HTML_TABLE.finditer(text))
    if not matches:
        return None
    match = matches[0] if first else matches[-1]
    before, table, after = text[: match.start()], match.group(0), text[match.end() :]
    if not first and after.strip():
        return None
    if first and before.strip() and not _is_continuation_prefix(before):
        return None
    return before, table, after


def _is_continuation_prefix(text: str) -> bool:
    """Return true only for a page prefix consisting of a continuation label/header."""
    visible = re.sub(r"<[^>]+>", " ", text)
    visible = html.unescape(visible)
    visible = re.sub(r"\s+", " ", visible).strip()
    if not visible or len(visible) > 100:
        return False
    # The repeated document header and continuation label may appear in either order.
    without_header = _REPEATED_HEADER.sub(" ", visible)
    without_label = _CONTINUATION_LABEL.sub(" ", without_header)
    return bool(_CONTINUATION_LABEL.search(visible)) and not without_label.strip()


def _boundary_gfm(text: str, first: bool) -> tuple[str, str, str] | None:
    lines = text.splitlines(keepends=True)
    if len(lines) < 2:
        return None
    indexes = range(len(lines) - 2) if first else range(len(lines) - 2, -1, -1)
    for index in indexes:
        if not lines[index].lstrip().startswith("|") or not _GFM_SEPARATOR.match(lines[index + 1].rstrip("\r\n")):
            continue
        end = index + 2
        while end < len(lines) and "|" in lines[end]:
            end += 1
        prefix = "".join(lines[:index])
        if (first and prefix.strip() and not _is_continuation_prefix(prefix)) or (not first and "".join(lines[end:]).strip()):
            continue
        return "".join(lines[:index]), "".join(lines[index:end]), "".join(lines[end:])
    return None


def _merge_gfm_tables(previous: str, following: str) -> tuple[str, bool]:
    previous_lines = previous.splitlines()
    following_lines = following.splitlines()
    if len(previous_lines) < 2 or len(following_lines) < 2:
        return previous, False
    previous_header = [cell.strip() for cell in previous_lines[0].strip("|").split("|")]
    following_header = [cell.strip() for cell in following_lines[0].strip("|").split("|")]
    if len(previous_header) != len(following_header) or previous_header != following_header:
        return previous, False
    rows = following_lines[2:]
    merged = "\n".join(previous_lines + rows)
    return merged, True


def merge_cross_page_tables(page_markdowns: list[str]) -> tuple[str, list[dict[str, Any]]]:
    """Merge only high-confidence table fragments touching adjacent page boundaries."""
    pages = list(page_markdowns)
    page_numbers = list(range(1, len(pages) + 1))
    merges: list[dict[str, Any]] = []
    index = 1
    while index < len(pages):
        previous_html = _boundary_html(pages[index - 1], first=False)
        following_html = _boundary_html(pages[index], first=True)
        if previous_html and following_html:
            merged, did_merge = _merge_html_tables(previous_html[1], following_html[1])
            if did_merge:
                pages[index - 1] = previous_html[0] + merged
                merges.append({"previous_page": page_numbers[index - 1], "next_page": page_numbers[index], "format": "html"})
                if following_html[2].strip():
                    pages[index] = following_html[2]
                    index += 1
                else:
                    pages.pop(index)
                    page_numbers.pop(index)
                continue

        previous_gfm = _boundary_gfm(pages[index - 1], first=False)
        following_gfm = _boundary_gfm(pages[index], first=True)
        if previous_gfm and following_gfm:
            merged, did_merge = _merge_gfm_tables(previous_gfm[1], following_gfm[1])
            if did_merge:
                pages[index - 1] = previous_gfm[0] + merged
                merges.append({"previous_page": page_numbers[index - 1], "next_page": page_numbers[index], "format": "gfm"})
                if following_gfm[2].strip():
                    pages[index] = following_gfm[2]
                    index += 1
                else:
                    pages.pop(index)
                    page_numbers.pop(index)
                continue
        index += 1
    return "\n\n".join(page.rstrip() for page in pages if page.strip()) + "\n", merges
