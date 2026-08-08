"""Validation and conservative normalization for official GFM table output."""

from __future__ import annotations

from dataclasses import dataclass
import re
from typing import Iterable


TABLE_NORMALIZER_VERSION = "5"
_ALIGNMENT_CELL = re.compile(r"^:?-{3,}:?$")
_HTML_CELL = re.compile(r"(<t[dh]\b[^>]*>)(.*?)(</t[dh]\s*>)", re.IGNORECASE | re.DOTALL)
_INLINE_MATH = re.compile(r"\$([^$\r\n]{1,120})\$")
_SIMPLE_TEX_SYMBOLS = {
    r"\mu": "μ",
    r"\times": "×",
    r"\degree": "°",
    r"\circ": "°",
    r"\pm": "±",
    r"\leq": "≤",
    r"\geq": "≥",
    r"\Omega": "Ω",
}
_SIMPLE_MATH_TEXT = re.compile(r"[A-Za-z0-9μ×°±≤≥Ω% .,+\-=/()]+$")


class TableParseError(ValueError):
    """Raised when a candidate table cannot be represented as a GFM grid."""


@dataclass(frozen=True)
class TableCell:
    text: str


@dataclass(frozen=True)
class TableRow:
    cells: tuple[TableCell, ...]


@dataclass(frozen=True)
class Table:
    header: TableRow
    rows: tuple[TableRow, ...]
    alignments: tuple[str, ...]


def _split_row(line: str) -> list[str]:
    """Split a pipe row while preserving escaped pipes in cells."""
    line = line.strip()
    if line.startswith("|"):
        line = line[1:]
    if line.endswith("|") and not line.endswith(r"\|"):
        line = line[:-1]

    cells: list[str] = []
    current: list[str] = []
    escaped = False
    for char in line:
        if escaped:
            current.append("|" if char == "|" else "\\" + char)
            escaped = False
        elif char == "\\":
            escaped = True
        elif char == "|":
            cells.append("".join(current).strip())
            current = []
        else:
            current.append(char)
    if escaped:
        current.append("\\")
    cells.append("".join(current).strip())
    return cells


def _is_separator(line: str, columns: int) -> bool:
    cells = _split_row(line)
    return len(cells) == columns and all(_ALIGNMENT_CELL.fullmatch(cell.replace(" ", "")) for cell in cells)


def _is_table_row(line: str) -> bool:
    return "|" in line and not line.lstrip().startswith("```")


def parse_table(lines: Iterable[str]) -> Table:
    """Parse one complete GFM table, rejecting irregular rows rather than repairing them."""
    table_lines = list(lines)
    if len(table_lines) < 2:
        raise TableParseError("A GFM table requires a header and separator row.")
    if not _is_table_row(table_lines[0]):
        raise TableParseError("The table header is not a pipe row.")

    header_cells = _split_row(table_lines[0])
    if not header_cells or not _is_separator(table_lines[1], len(header_cells)):
        raise TableParseError("The table separator does not match its header.")

    rows: list[TableRow] = []
    for line in table_lines[2:]:
        if not _is_table_row(line):
            raise TableParseError("A table data row is not a pipe row.")
        cells = _split_row(line)
        if len(cells) != len(header_cells):
            raise TableParseError(
                f"Expected {len(header_cells)} columns but found {len(cells)}."
            )
        rows.append(TableRow(tuple(TableCell(cell.replace("\n", "<br>")) for cell in cells)))

    separator_cells = _split_row(table_lines[1])
    return Table(
        header=TableRow(tuple(TableCell(cell.replace("\n", "<br>")) for cell in header_cells)),
        rows=tuple(rows),
        alignments=tuple(cell.replace(" ", "") for cell in separator_cells),
    )


def validate_table(table: Table) -> None:
    columns = len(table.header.cells)
    if columns == 0:
        raise TableParseError("A table must have at least one column.")
    if len(table.alignments) != columns:
        raise TableParseError("The separator column count does not match the header.")
    if not all(_ALIGNMENT_CELL.fullmatch(alignment) for alignment in table.alignments):
        raise TableParseError("The table separator contains an invalid alignment cell.")
    if any(len(row.cells) != columns for row in table.rows):
        raise TableParseError("Table rows have inconsistent column counts.")


def _render_row(row: TableRow) -> str:
    return "| " + " | ".join(
        cell.text.replace(r"\r\n", "<br>")
        .replace(r"\n", "<br>")
        .replace("\r\n", "\n")
        .replace("\n", "<br>")
        .replace("|", r"\|")
        for cell in row.cells
    ) + " |"


def _normalize_cell_line_breaks(text: str) -> str:
    return (
        text.replace(r"\r\n", "<br>")
        .replace(r"\n", "<br>")
        .replace("\r\n", "\n")
        .replace("\n", "<br>")
    )


def _normalize_html_table_line_breaks(markdown: str) -> str:
    def replace_cell(match: re.Match[str]) -> str:
        return match.group(1) + _normalize_cell_line_breaks(match.group(2)) + match.group(3)

    return _HTML_CELL.sub(replace_cell, markdown)


_SIMPLE_TEX_SYMBOLS.update(
    {
        r"\phi": "\u03c6",
        r"\varphi": "\u03c6",
        r"\eta": "\u03b7",
        r"\tau": "\u03c4",
        r"\theta": "\u03b8",
        r"\alpha": "\u03b1",
        r"\beta": "\u03b2",
        r"\gamma": "\u03b3",
        r"\Delta": "\u0394",
        r"\cdot": "\u00b7",
        r"\leqslant": "\u2264",
        r"\geqslant": "\u2265",
    }
)
_SIMPLE_MATH_TEXT = re.compile(r"[A-Za-z0-9\u03bc\u03c6\u03b7\u03c4\u03b8\u03b1\u03b2\u03b3\u0394\u03a9\u00d7\u00b0\u00b1\u2264\u2265% .,+\-=_^/()\u00b7]+$")
_SIMPLE_MATH_TAGS = re.compile(r"</?(?:sub|sup)>")


def _normalize_simple_inline_math(markdown: str) -> str:
    def simplify(expression: str) -> str | None:
        expression = expression.strip()
        for tex, replacement in sorted(_SIMPLE_TEX_SYMBOLS.items(), key=lambda item: len(item[0]), reverse=True):
            expression = expression.replace(tex, replacement)
        expression = re.sub(r"\\([%{}_$])", r"\1", expression)
        expression = re.sub(r"\\(?:left|right)\b", "", expression)
        expression = re.sub(r"\\[,;!]", "", expression)
        expression = re.sub(r"\\\s+", " ", expression)
        expression = expression.replace("~", " ")
        expression = re.sub(
            r"(?<!\\)_(?:\{([^{}]*)\}|([A-Za-z0-9]))",
            lambda match: f"<sub>{match.group(1) or match.group(2)}</sub>",
            expression,
        )
        expression = re.sub(
            r"(?<!\\)\^(?:\{([^{}]*)\}|([A-Za-z0-9+\-]))",
            lambda match: f"<sup>{match.group(1) or match.group(2)}</sup>",
            expression,
        )
        expression = expression.replace("{", "").replace("}", "")
        expression = re.sub(r"\s+", " ", expression).strip()
        plain_expression = _SIMPLE_MATH_TAGS.sub("", expression)
        if "\\" in expression or not _SIMPLE_MATH_TEXT.fullmatch(plain_expression):
            return None
        return expression

    def replace_math(match: re.Match[str]) -> str:
        simplified = simplify(match.group(1))
        return simplified if simplified is not None else match.group(0)

    return _INLINE_MATH.sub(replace_math, markdown)


def render_table(table: Table) -> str:
    validate_table(table)
    lines = [_render_row(table.header), "| " + " | ".join(table.alignments) + " |"]
    lines.extend(_render_row(row) for row in table.rows)
    return "\n".join(lines)


def normalize_markdown_tables(markdown: str) -> tuple[str, list[str]]:
    """Normalize well-formed GFM tables and retain ambiguous official Markdown."""
    markdown = _normalize_html_table_line_breaks(markdown)
    markdown = _normalize_simple_inline_math(markdown)

    lines = markdown.splitlines()
    normalized: list[str] = []
    warnings: list[str] = []
    index = 0
    in_fence = False
    while index < len(lines):
        line = lines[index]
        if line.lstrip().startswith("```"):
            in_fence = not in_fence
            normalized.append(line)
            index += 1
            continue
        if in_fence or not _is_table_row(line) or index + 1 >= len(lines):
            normalized.append(line)
            index += 1
            continue

        candidate = [line, lines[index + 1]]
        end = index + 2
        while end < len(lines) and _is_table_row(lines[end]):
            candidate.append(lines[end])
            end += 1
        try:
            table = parse_table(candidate)
            normalized.extend(render_table(table).splitlines())
        except TableParseError as error:
            # Only flag a pipe block that looks like an attempted table. Plain prose
            # containing a pipe must remain untouched.
            if "---" in candidate[1] or ":--" in candidate[1]:
                warning = f"Unvalidated official table near Markdown line {index + 1}: {error}"
                warnings.append(warning)
            normalized.extend(candidate)
        index = end

    suffix = "\n" if markdown.endswith("\n") else ""
    return "\n".join(normalized) + suffix, warnings
