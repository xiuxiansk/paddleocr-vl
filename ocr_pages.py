"""Single-page input generation and terminal progress for OCR requests."""

from __future__ import annotations

import os
import sys
import time
from pathlib import Path
from tempfile import TemporaryDirectory
from typing import Any, Callable, Iterator

from ocr_files import save_official_result
from ocr_settings import PAGES_PER_BATCH


def format_duration(seconds: float) -> str:
    total_seconds = max(0, round(seconds))
    hours, remainder = divmod(total_seconds, 3600)
    minutes, seconds = divmod(remainder, 60)
    return f"{hours:02}:{minutes:02}:{seconds:02}"


class ProgressDisplay:
    """Keep OCR progress within one line when writing to an interactive terminal."""

    def __init__(self, stream: Any, completed_pages: int = 0) -> None:
        self.stream = stream
        self.interactive = stream.isatty() and os.environ.get("TERM") != "dumb"
        self.rendered = False
        self.completed_message = ""
        self.completed_pages = completed_pages

    def render(self, message: str) -> None:
        if not self.interactive:
            print(message, file=self.stream)
            return
        self.stream.write(f"\r\x1b[2K{message}")
        self.stream.flush()
        self.rendered = True

    def start_batch(self, first_page: int, batch_pages: int, total_pages: int) -> None:
        if not self.completed_message:
            self.completed_message = f"已完成 {self.completed_pages}/{total_pages} 页"
            self.render(self.completed_message)

    def complete_page(self, message: str) -> None:
        self.completed_message = message
        self.render(message)

    def finish(self) -> None:
        if self.interactive:
            self.stream.write("\n")
            self.stream.flush()


def iter_document_batches(input_path: Path, first_page: int = 1) -> Iterator[tuple[int, int, Path, int]]:
    """Yield temporary PDFs containing up to the configured number of pages."""
    if first_page < 1:
        raise RuntimeError("The first page must be positive.")
    if input_path.suffix.casefold() != ".pdf":
        if first_page == 1:
            yield 1, 1, input_path, 1
        elif first_page > 2:
            raise RuntimeError("The saved checkpoint has more pages than the input document.")
        return
    try:
        import fitz
    except ImportError as error:
        raise RuntimeError("PDF page processing requires PyMuPDF. Install the fixed dependencies with: pip install -r requirements.txt") from error

    with fitz.open(input_path) as document:
        if document.page_count == 0:
            raise RuntimeError("The PDF contains no pages.")
        if first_page > document.page_count + 1:
            raise RuntimeError("The saved checkpoint has more pages than the input document.")
        with TemporaryDirectory(prefix="paddleocr-vl-pages-") as temporary_directory:
            temporary_dir = Path(temporary_directory)
            for batch_first in range(first_page, document.page_count + 1, PAGES_PER_BATCH):
                batch_last = min(batch_first + PAGES_PER_BATCH - 1, document.page_count)
                page_path = temporary_dir / f"pages-{batch_first:04}-{batch_last:04}.pdf"
                page_document = fitz.open()
                try:
                    page_document.insert_pdf(document, from_page=batch_first - 1, to_page=batch_last - 1)
                    page_document.save(page_path)
                finally:
                    page_document.close()
                yield batch_first, document.page_count, page_path, batch_last - batch_first + 1


def stream_official_results(
    pipeline: Any, input_path: Path, official_dir: Path, started: float | None = None,
    saved_results: list[tuple[Path, Path]] | None = None,
    on_result_saved: Callable[[list[tuple[Path, Path]], int], None] | None = None,
) -> list[tuple[Path, Path]]:
    saved = list(saved_results or [])
    resumed_pages = len(saved)
    started = time.perf_counter() if started is None else started
    progress = ProgressDisplay(sys.stderr, completed_pages=resumed_pages)
    for first_page, total_pages, batch_input_path, batch_pages in iter_document_batches(input_path, resumed_pages + 1):
        progress.start_batch(first_page, batch_pages, total_pages)
        page_results = list(pipeline.predict_iter(str(batch_input_path)))
        if len(page_results) != batch_pages:
            raise RuntimeError(
                f"The official pipeline returned {len(page_results)} results for pages {first_page}-{first_page + batch_pages - 1}; expected {batch_pages}."
            )
        for offset, result in enumerate(page_results):
            page_number = first_page + offset
            saved.append(save_official_result(result, page_number, official_dir))
            if on_result_saved is not None:
                on_result_saved(saved, total_pages)
        completed_page = first_page + batch_pages - 1
        elapsed = time.perf_counter() - started
        message = f"已完成第 {completed_page}/{total_pages} 页 | 已用 {format_duration(elapsed)}"
        if completed_page < total_pages:
            processed_pages = completed_page - resumed_pages
            remaining = max(0, elapsed / processed_pages * (total_pages - completed_page))
            message += f" | 预计剩余 {format_duration(remaining)}"
        progress.complete_page(message)
    if not saved:
        raise RuntimeError("The official pipeline returned no results.")
    progress.finish()
    return saved
