"""Rebase locally saved image references for the aggregate Markdown file."""

from __future__ import annotations

import os
import re
from pathlib import Path


MARKDOWN_IMAGE_REWRITER_VERSION = "1"
_HTML_IMAGE_SOURCE = re.compile(
    r"(?P<prefix><img\b[^>]*?\bsrc\s*=\s*)(?P<quote>[\"'])(?P<source>.*?)(?P=quote)",
    re.IGNORECASE,
)
_MARKDOWN_IMAGE_SOURCE = re.compile(
    r"(?P<prefix>!\[[^\]]*\]\()(?P<source><[^>]+>|[^)\s]+)(?P<suffix>\s+(?:\"[^\"]*\"|'[^']*'))?\)",
)
_WINDOWS_ABSOLUTE_PATH = re.compile(r"^[A-Za-z]:[\\/]")


def _is_local_relative_path(source: str) -> bool:
    lowered = source.casefold()
    return not (
        not source
        or source.startswith(("/", "\\", "#"))
        or _WINDOWS_ABSOLUTE_PATH.match(source)
        or "://" in source
        or lowered.startswith(("data:", "file:", "mailto:"))
    )


def rebase_image_path(source: str, source_directory: Path, output_directory: Path) -> str:
    """Return a local image path relative to the aggregate Markdown directory."""
    if not _is_local_relative_path(source):
        return source
    suffix_start = min((index for index in (source.find("?"), source.find("#")) if index >= 0), default=len(source))
    path_part, suffix = source[:suffix_start], source[suffix_start:]
    rebased = os.path.relpath(source_directory / Path(path_part), output_directory)
    return Path(rebased).as_posix() + suffix


def rebase_markdown_images(markdown: str, source_directory: Path, output_directory: Path) -> str:
    """Rebase local HTML and GFM image paths without changing their document position."""
    def replace_html(match: re.Match[str]) -> str:
        return match.group("prefix") + match.group("quote") + rebase_image_path(
            match.group("source"), source_directory, output_directory
        ) + match.group("quote")

    def replace_markdown(match: re.Match[str]) -> str:
        source = match.group("source")
        wrapped = source.startswith("<") and source.endswith(">")
        raw_source = source[1:-1] if wrapped else source
        rebased = rebase_image_path(raw_source, source_directory, output_directory)
        return match.group("prefix") + (f"<{rebased}>" if wrapped else rebased) + (match.group("suffix") or "") + ")"

    markdown = _HTML_IMAGE_SOURCE.sub(replace_html, markdown)
    return _MARKDOWN_IMAGE_SOURCE.sub(replace_markdown, markdown)
