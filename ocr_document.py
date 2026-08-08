#!/usr/bin/env python3
"""Command-line entry point for the PaddleOCR-VL document parser."""

from __future__ import annotations

import argparse
import sys
import time
from pathlib import Path

from ocr_files import (
    artifact_paths,
    cache_key,
    cached_output,
    checkpoint_is_complete,
    compatible_completed_results,
    default_output_dir,
    manifest_payload,
    normalized_markdown_pages,
    resumable_results,
    sha256_file,
    write_checkpoint,
    write_json,
    write_text,
)
from ocr_pages import stream_official_results
from ocr_runtime import build_pipeline, model_hashes, preflight_server, runtime_versions, server_activity, utc_now
from ocr_settings import DEFAULT_ENDPOINT, KEEP_DIAGNOSTICS, PIPELINE_VERSION, SUPPORTED_SUFFIXES
from ocr_settings import MERGE_CROSS_PAGE_TABLES
from table_merge import merge_cross_page_tables
from table_markdown import TableParseError


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="Parse a PDF or image with the official PaddleOCR-VL v1.6 pipeline.")
    parser.add_argument("input", type=Path, help="Input PDF, PNG, JPG, JPEG, or WEBP file")
    parser.add_argument("--output-dir", type=Path, help="Directory for artifacts, final Markdown, and manifest")
    parser.add_argument("--force", action="store_true", help="Ignore a matching successful cache entry")
    return parser.parse_args()


def main() -> int:
    args = parse_args()
    input_path = args.input.resolve()
    if not input_path.is_file():
        raise RuntimeError(f"Input file was not found: {input_path}")
    if input_path.suffix.casefold() not in SUPPORTED_SUFFIXES:
        raise RuntimeError("Unsupported input type. Use PDF, PNG, JPG, JPEG, or WEBP.")

    paths = artifact_paths(input_path, (args.output_dir or default_output_dir(input_path)).resolve())
    versions = runtime_versions()
    model_id = preflight_server(DEFAULT_ENDPOINT)
    input_hash = sha256_file(input_path)
    hashes = model_hashes()
    key = cache_key(input_hash, DEFAULT_ENDPOINT, KEEP_DIAGNOSTICS, model_id, versions, hashes)
    if not args.force and cached_output(paths, key):
        print(paths["final_markdown"])
        return 0

    reuse_complete = [] if args.force else compatible_completed_results(
        paths, input_hash, DEFAULT_ENDPOINT, model_id, versions, hashes
    )
    saved = reuse_complete or ([] if args.force else resumable_results(paths, key))
    if not reuse_complete and not args.force and checkpoint_is_complete(paths, len(saved)):
        reuse_complete = saved
    if saved:
        if reuse_complete:
            print(f"Rebuilding final Markdown from {len(saved)} saved pages.", file=sys.stderr)
        else:
            print(f"Resuming from page {len(saved) + 1}.", file=sys.stderr)
    if not reuse_complete:
        print(f"Parsing {input_path.name} with official PaddleOCRVL {PIPELINE_VERSION}...", file=sys.stderr)

    started_at = utc_now()
    started = time.perf_counter()
    manifest_arguments = {
        "input_path": input_path,
        "input_hash": input_hash,
        "key": key,
        "model_id": model_id,
        "versions": versions,
        "hashes": hashes,
        "started_at": started_at,
        "execution_seconds": 0.0,
        "keep_diagnostics": KEEP_DIAGNOSTICS,
        "merge_cross_page_tables": MERGE_CROSS_PAGE_TABLES,
    }

    def checkpoint(current_saved: list[tuple[Path, Path]], total_pages: int) -> None:
        write_checkpoint(
            paths,
            current_saved,
            total_pages,
            {**manifest_arguments, "execution_seconds": time.perf_counter() - started},
        )

    if not reuse_complete:
        with server_activity(DEFAULT_ENDPOINT):
            saved = stream_official_results(
                build_pipeline(DEFAULT_ENDPOINT),
                input_path,
                paths["official_dir"],
                started,
                saved_results=saved,
                on_result_saved=checkpoint,
            )

    page_markdowns, diagnostics = normalized_markdown_pages(
        [markdown_path for _, markdown_path in saved], paths["final_markdown"]
    )
    merge_records: list[dict[str, object]] = []
    if MERGE_CROSS_PAGE_TABLES:
        final_markdown, merge_records = merge_cross_page_tables(page_markdowns)
    else:
        final_markdown = "\n\n".join(page for page in page_markdowns if page) + "\n"
    write_text(paths["final_markdown"], final_markdown)
    manifest = manifest_payload(
        status="success",
        paths=paths,
        saved=saved,
        total_pages=len(saved),
        table_diagnostics=diagnostics,
        cross_page_merges=merge_records,
        **{**manifest_arguments, "execution_seconds": time.perf_counter() - started},
    )
    write_json(paths["manifest"], manifest)
    print(paths["final_markdown"])
    return 0


if __name__ == "__main__":
    try:
        raise SystemExit(main())
    except (RuntimeError, TableParseError) as error:
        print(f"error: {error}", file=sys.stderr)
        raise SystemExit(1)
