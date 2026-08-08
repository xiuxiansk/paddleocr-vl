"""Persistent OCR artifacts, cache state, and incremental manifests."""

from __future__ import annotations

import hashlib
import json
import uuid
from datetime import datetime, timezone
from pathlib import Path
from typing import Any

from markdown_images import MARKDOWN_IMAGE_REWRITER_VERSION, rebase_markdown_images
from ocr_settings import DEFAULT_ENDPOINT, MERGE_CROSS_PAGE_TABLES, PIPELINE_VERSION, TABLE_MODE
from table_merge import CROSS_PAGE_MERGER_VERSION
from table_markdown import TABLE_NORMALIZER_VERSION, normalize_markdown_tables


def utc_now() -> str:
    return datetime.now(timezone.utc).isoformat()


def write_text(path: Path, content: str) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    temporary_path = path.with_name(f".{path.name}.{uuid.uuid4().hex}.tmp")
    temporary_path.write_text(content, encoding="utf-8")
    temporary_path.replace(path)


def write_json(path: Path, content: dict[str, Any]) -> None:
    write_text(path, json.dumps(content, ensure_ascii=False, indent=2, sort_keys=True) + "\n")


def sha256_file(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as file:
        for chunk in iter(lambda: file.read(1024 * 1024), b""):
            digest.update(chunk)
    return digest.hexdigest()


def artifact_paths(input_path: Path, output_dir: Path) -> dict[str, Path]:
    stem = input_path.stem
    return {
        "final_markdown": output_dir / f"{stem}.ocr.md",
        "manifest": output_dir / f"{stem}.ocr.manifest.json",
        "official_dir": output_dir / f"{stem}.official",
    }


def default_output_dir(input_path: Path) -> Path:
    return input_path.parent / f"{input_path.stem}.ocr"


def cache_key(
    input_hash: str,
    endpoint: str,
    keep_diagnostics: bool,
    model_id: str,
    versions: dict[str, str],
    hashes: dict[str, str | None],
) -> str:
    settings = {
        "input_sha256": input_hash,
        "endpoint": endpoint.rstrip("/"),
        "pipeline_version": PIPELINE_VERSION,
        "table_mode": TABLE_MODE,
        "keep_diagnostics": keep_diagnostics,
        "table_normalizer_version": TABLE_NORMALIZER_VERSION,
        "markdown_image_rewriter_version": MARKDOWN_IMAGE_REWRITER_VERSION,
        "cross_page_merger_version": CROSS_PAGE_MERGER_VERSION,
        "merge_cross_page_tables": MERGE_CROSS_PAGE_TABLES,
        "model_id": model_id,
        "versions": versions,
        "model_hashes": hashes,
    }
    return hashlib.sha256(json.dumps(settings, sort_keys=True).encode("utf-8")).hexdigest()


def cached_output(paths: dict[str, Path], expected_key: str) -> bool:
    manifest_path = paths["manifest"]
    if not manifest_path.is_file() or not paths["final_markdown"].is_file():
        return False
    try:
        manifest = json.loads(manifest_path.read_text(encoding="utf-8"))
        artifacts = manifest.get("official_artifacts", [])
        artifacts_exist = bool(artifacts) and all(
            Path(artifact["json"]).is_file() and Path(artifact["markdown"]).is_file() for artifact in artifacts
        )
    except (json.JSONDecodeError, KeyError, TypeError):
        return False
    return manifest.get("status") == "success" and manifest.get("cache_key") == expected_key and artifacts_exist


def resumable_results(paths: dict[str, Path], expected_key: str) -> list[tuple[Path, Path]]:
    """Return a validated consecutive prefix saved by an interrupted run."""
    manifest_path = paths["manifest"]
    if not manifest_path.is_file():
        return []
    try:
        manifest = json.loads(manifest_path.read_text(encoding="utf-8"))
    except json.JSONDecodeError:
        return []
    if manifest.get("status") != "in_progress" or manifest.get("cache_key") != expected_key:
        return []

    try:
        artifacts = manifest.get("official_artifacts", [])
        if manifest.get("completed_pages") != len(artifacts):
            return []
        saved = []
        for expected_index, artifact in enumerate(artifacts, start=1):
            if artifact["result_index"] != expected_index:
                return []
            json_path = Path(artifact["json"])
            markdown_path = Path(artifact["markdown"])
            if not json_path.is_file() or not markdown_path.is_file():
                return []
            saved.append((json_path, markdown_path))
        total_pages = manifest.get("total_pages")
        if isinstance(total_pages, int) and total_pages >= len(saved):
            for expected_index in range(len(saved) + 1, total_pages + 1):
                json_path = paths["official_dir"] / f"result-{expected_index:04}.json"
                markdown_path = paths["official_dir"] / f"result-{expected_index:04}.md"
                if not json_path.is_file() or not markdown_path.is_file():
                    break
                saved.append((json_path, markdown_path))
        return saved
    except (KeyError, TypeError):
        return []


def compatible_completed_results(
    paths: dict[str, Path], input_hash: str, endpoint: str, model_id: str,
    versions: dict[str, str], hashes: dict[str, str | None],
) -> list[tuple[Path, Path]]:
    """Reuse completed OCR artifacts when only post-processing settings changed."""
    try:
        manifest = json.loads(paths["manifest"].read_text(encoding="utf-8"))
        if manifest.get("status") != "success":
            return []
        if manifest.get("input", {}).get("sha256") != input_hash:
            return []
        if manifest.get("endpoint") != endpoint or manifest.get("pipeline_version") != PIPELINE_VERSION:
            return []
        if manifest.get("versions") != versions or manifest.get("model", {}).get("id") != model_id:
            return []
        if manifest.get("model", {}).get("hashes") != hashes:
            return []
        artifacts = manifest.get("official_artifacts", [])
        if not artifacts or len(artifacts) != manifest.get("total_pages"):
            return []
        saved = []
        for expected_index, artifact in enumerate(artifacts, start=1):
            if artifact.get("result_index") != expected_index:
                return []
            json_path = Path(artifact["json"])
            markdown_path = Path(artifact["markdown"])
            if not json_path.is_file() or not markdown_path.is_file():
                return []
            saved.append((json_path, markdown_path))
        return saved
    except (OSError, json.JSONDecodeError, KeyError, TypeError):
        return []


def checkpoint_is_complete(paths: dict[str, Path], page_count: int) -> bool:
    try:
        manifest = json.loads(paths["manifest"].read_text(encoding="utf-8"))
        return manifest.get("status") == "in_progress" and manifest.get("total_pages") == page_count
    except (OSError, json.JSONDecodeError, TypeError):
        return False


def save_official_result(result: Any, result_index: int, official_dir: Path) -> tuple[Path, Path]:
    official_dir.mkdir(parents=True, exist_ok=True)
    json_path = official_dir / f"result-{result_index:04}.json"
    markdown_path = official_dir / f"result-{result_index:04}.md"
    try:
        result.save_to_json(str(json_path))
        result.save_to_markdown(str(markdown_path))
    except (AttributeError, OSError, TypeError) as error:
        raise RuntimeError("The official result did not support explicit JSON and Markdown output paths.") from error
    if not json_path.is_file() or not markdown_path.is_file():
        raise RuntimeError("The official result did not create the requested JSON and Markdown artifacts.")
    return json_path, markdown_path


def save_official_results(results: list[Any], official_dir: Path) -> list[tuple[Path, Path]]:
    if not results:
        raise RuntimeError("The official pipeline returned no results.")
    return [save_official_result(result, index, official_dir) for index, result in enumerate(results, start=1)]


def normalized_markdown_pages(
    markdown_paths: list[Path], final_markdown_path: Path | None = None,
) -> tuple[list[str], list[dict[str, Any]]]:
    pages: list[str] = []
    diagnostics: list[dict[str, Any]] = []
    for result_index, markdown_path in enumerate(markdown_paths, start=1):
        normalized, warnings = normalize_markdown_tables(markdown_path.read_text(encoding="utf-8"))
        if final_markdown_path is not None:
            normalized = rebase_markdown_images(normalized, markdown_path.parent, final_markdown_path.parent)
        pages.append(normalized.rstrip())
        diagnostics.append({"result_index": result_index, "warnings": warnings})
    return pages, diagnostics


def build_final_markdown(markdown_paths: list[Path], final_markdown_path: Path | None = None) -> tuple[str, list[dict[str, Any]]]:
    pages, diagnostics = normalized_markdown_pages(markdown_paths, final_markdown_path)
    return "\n\n".join(page for page in pages if page) + "\n", diagnostics


def manifest_payload(
    *, status: str, paths: dict[str, Path], input_path: Path, input_hash: str, key: str, model_id: str,
    versions: dict[str, str], hashes: dict[str, str | None], saved: list[tuple[Path, Path]], total_pages: int,
    started_at: str, execution_seconds: float, table_diagnostics: list[dict[str, Any]], keep_diagnostics: bool,
    merge_cross_page_tables: bool = MERGE_CROSS_PAGE_TABLES,
    cross_page_merges: list[dict[str, Any]] | None = None,
) -> dict[str, Any]:
    return {
        "status": status,
        "created_at": utc_now(),
        "started_at": started_at,
        "execution_seconds": round(execution_seconds, 3),
        "cache_key": key,
        "input": {"path": str(input_path), "sha256": input_hash, "type": input_path.suffix.casefold().lstrip("."), "processing_scope": "full document"},
        "pipeline_version": PIPELINE_VERSION,
        "versions": versions,
        "model": {"id": model_id, "hashes": hashes},
        "endpoint": DEFAULT_ENDPOINT,
        "table_mode": TABLE_MODE,
        "table_normalizer_version": TABLE_NORMALIZER_VERSION,
        "markdown_image_rewriter_version": MARKDOWN_IMAGE_REWRITER_VERSION,
        "merge_cross_page_tables": merge_cross_page_tables,
        "cross_page_merges": cross_page_merges or [],
        "cross_page_merger_version": CROSS_PAGE_MERGER_VERSION,
        "completed_pages": len(saved),
        "total_pages": total_pages,
        "official_artifacts": [
            {"result_index": index, "json": str(json_path), "markdown": str(markdown_path)}
            for index, (json_path, markdown_path) in enumerate(saved, start=1)
        ],
        "final_markdown": str(paths["final_markdown"]),
        "table_warnings": [
            {"result_index": item["result_index"], "warning": warning}
            for item in table_diagnostics for warning in item["warnings"]
        ],
        "diagnostics": table_diagnostics if keep_diagnostics else [],
    }


def write_checkpoint(paths: dict[str, Path], saved: list[tuple[Path, Path]], total_pages: int, manifest_arguments: dict[str, Any]) -> None:
    """Persist the raw page list first, then the current aggregate Markdown."""
    pending = manifest_payload(status="in_progress", paths=paths, saved=saved, total_pages=total_pages, table_diagnostics=[], **manifest_arguments)
    write_json(paths["manifest"], pending)
    final_markdown, diagnostics = build_final_markdown(
        [markdown_path for _, markdown_path in saved], paths["final_markdown"]
    )
    write_text(paths["final_markdown"], final_markdown)
    checkpoint = manifest_payload(status="in_progress", paths=paths, saved=saved, total_pages=total_pages, table_diagnostics=diagnostics, **manifest_arguments)
    write_json(paths["manifest"], checkpoint)
