"""Runtime checks and local PaddleOCR-VL server coordination."""

from __future__ import annotations

import importlib.metadata
import json
import os
import threading
import uuid
import warnings
from contextlib import contextmanager
from datetime import datetime, timezone
from pathlib import Path
from typing import Iterator
from urllib.error import HTTPError, URLError
from urllib.parse import urlparse
from urllib.request import urlopen

from ocr_files import sha256_file
from ocr_settings import EXPECTED_MODEL_FRAGMENT, MODEL_DIRECTORY, PINNED_VERSIONS, PROJECT_ROOT, PIPELINE_VERSION


os.environ.setdefault("PADDLE_PDX_MODEL_SOURCE", "modelscope")
os.environ.setdefault("PADDLE_PDX_DISABLE_MODEL_SOURCE_CHECK", "True")
warnings.filterwarnings(
    "ignore",
    message=r"No ccache found\.",
    category=UserWarning,
    module=r"paddle\.utils\.cpp_extension\.extension_utils",
)
warnings.filterwarnings(
    "ignore",
    message=r"'llama-cpp-server' does not support `(min_pixels|max_pixels)`\.",
    category=UserWarning,
    module=r"paddlex\.inference\.models\.doc_vlm\.predictor",
)


def utc_now() -> str:
    return datetime.now(timezone.utc).isoformat()


def package_version(distribution: str) -> str:
    try:
        return importlib.metadata.version(distribution)
    except importlib.metadata.PackageNotFoundError as error:
        raise RuntimeError(
            f"Missing required package {distribution}. Install the fixed dependencies with: pip install -r requirements.txt"
        ) from error


def service_base(endpoint: str) -> str:
    parsed = urlparse(endpoint)
    if parsed.scheme not in {"http", "https"} or not parsed.hostname:
        raise RuntimeError(f"Invalid endpoint: {endpoint}")
    path = parsed.path.rstrip("/")
    if path.endswith("/v1"):
        path = path[:-3]
    return parsed._replace(path=path, params="", query="", fragment="").geturl().rstrip("/")


def request_json(url: str, timeout: int = 30) -> dict[str, object]:
    try:
        with urlopen(url, timeout=timeout) as response:
            return json.loads(response.read().decode("utf-8"))
    except HTTPError as error:
        detail = error.read().decode("utf-8", errors="replace")
        raise RuntimeError(f"Server returned HTTP {error.code} for {url}: {detail}") from error
    except (URLError, TimeoutError) as error:
        raise RuntimeError(f"Cannot reach OCR server at {url}: {error}") from error
    except json.JSONDecodeError as error:
        raise RuntimeError(f"Server returned invalid JSON from {url}.") from error


def preflight_server(endpoint: str) -> str:
    health = request_json(f"{service_base(endpoint)}/health")
    if health.get("status") != "ok":
        raise RuntimeError(f"OCR server health check did not return status 'ok': {health}")

    models = request_json(f"{endpoint.rstrip('/')}/models")
    data = models.get("data", [])
    ids = [entry.get("id") for entry in data if isinstance(entry, dict) and entry.get("id")] if isinstance(data, list) else []
    matching_ids = [model_id for model_id in ids if EXPECTED_MODEL_FRAGMENT in model_id.casefold()]
    if not matching_ids:
        reported = ", ".join(ids) if ids else "no models"
        raise RuntimeError(
            f"The server does not report a {EXPECTED_MODEL_FRAGMENT} model at {endpoint}/models (reported: {reported})."
        )
    return matching_ids[0]


@contextmanager
def server_activity(endpoint: str) -> Iterator[None]:
    """Refresh the local server watchdog while the official pipeline is active."""
    parsed = urlparse(endpoint)
    if parsed.hostname not in {"127.0.0.1", "localhost", "::1"}:
        yield
        return

    port = parsed.port or (443 if parsed.scheme == "https" else 80)
    logs = PROJECT_ROOT / "logs"
    activity_path = logs / f"llama-server-{port}.activity"
    busy_path = logs / f"llama-server-{port}.busy.{Path.cwd().name}.{uuid.uuid4().hex}"
    logs.mkdir(parents=True, exist_ok=True)
    stop = threading.Event()

    def mark_active() -> None:
        activity_path.write_text(utc_now(), encoding="utf-8")
        busy_path.touch()

    def refresh() -> None:
        while not stop.is_set():
            mark_active()
            stop.wait(15)

    mark_active()
    worker = threading.Thread(target=refresh, name="llama-server-activity", daemon=True)
    worker.start()
    try:
        yield
    finally:
        stop.set()
        worker.join(timeout=2)
        activity_path.write_text(utc_now(), encoding="utf-8")
        busy_path.unlink(missing_ok=True)


def model_hashes() -> dict[str, str | None]:
    files = {
        "gguf": MODEL_DIRECTORY / "PaddleOCR-VL-1.6-GGUF.gguf",
        "mmproj": MODEL_DIRECTORY / "PaddleOCR-VL-1.6-GGUF-mmproj.gguf",
    }
    return {name: sha256_file(path) if path.is_file() else None for name, path in files.items()}


def runtime_versions() -> dict[str, str]:
    versions = {distribution: package_version(distribution) for distribution in PINNED_VERSIONS}
    for distribution, expected in PINNED_VERSIONS.items():
        if versions[distribution] != expected:
            raise RuntimeError(f"{distribution} must be exactly {expected}; found {versions[distribution]}.")
    return versions


def build_pipeline(endpoint: str):
    try:
        from paddleocr import PaddleOCRVL
        from paddlex.utils.logging import setup_logging
    except ImportError as error:
        raise RuntimeError(
            "PaddleOCR-VL is unavailable. Install the fixed dependencies with: pip install -r requirements.txt"
        ) from error
    setup_logging("WARNING")
    return PaddleOCRVL(
        pipeline_version=PIPELINE_VERSION,
        vl_rec_backend="llama-cpp-server",
        vl_rec_server_url=endpoint,
    )
