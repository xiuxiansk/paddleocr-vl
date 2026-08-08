"""Static configuration shared by the OCR modules."""

from pathlib import Path


DEFAULT_ENDPOINT = "http://127.0.0.1:8088/v1"
PIPELINE_VERSION = "v1.6"
EXPECTED_MODEL_FRAGMENT = "paddleocr-vl-1.6"
TABLE_MODE = "auto"
SUPPORTED_SUFFIXES = {".pdf", ".png", ".jpg", ".jpeg", ".webp"}
PROJECT_ROOT = Path(__file__).resolve().parent
MODEL_DIRECTORY = PROJECT_ROOT / "models" / "PaddleOCR-VL-1.6-GGUF"
PINNED_VERSIONS = {
    "paddleocr": "3.7.0",
    "paddlepaddle": "3.3.1",
    "paddlex": "3.7.2",
    "PyMuPDF": "1.28.0",
    "huggingface-hub": "1.26.0",
}

# Smaller batches improve checkpoint granularity; larger batches improve throughput.
PAGES_PER_BATCH = 5
# Merge high-confidence table fragments once after the full document is converted.
MERGE_CROSS_PAGE_TABLES = True

# Record table validation details in the manifest when enabled.
KEEP_DIAGNOSTICS = False
