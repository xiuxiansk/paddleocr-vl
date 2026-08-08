import json
import tempfile
import unittest
from contextlib import redirect_stderr
from io import StringIO
from pathlib import Path
from unittest.mock import patch

import ocr_files
import ocr_pages
import ocr_runtime
from ocr_settings import PAGES_PER_BATCH


class FakeResult:
    def __init__(self, markdown: str, page_count: int | None = None):
        self.markdown = markdown
        self.page_count = page_count

    def save_to_json(self, path: str) -> None:
        Path(path).write_text('{"official": true}\n', encoding="utf-8")

    def save_to_markdown(self, path: str) -> None:
        Path(path).write_text(self.markdown, encoding="utf-8")

    def get(self, key: str):
        return self.page_count if key == "page_count" else None


class FakePipeline:
    def __init__(self, results, batch_sizes=None):
        self.results = results
        self.batch_sizes = batch_sizes or [1] * len(results)

    def predict_iter(self, input_path: str):
        for _ in range(self.batch_sizes.pop(0)):
            yield self.results.pop(0)


class InteractiveBuffer(StringIO):
    def isatty(self) -> bool:
        return True


class OcrDocumentTests(unittest.TestCase):
    def test_service_base_removes_openai_version_path(self):
        self.assertEqual("http://127.0.0.1:8088", ocr_runtime.service_base("http://127.0.0.1:8088/v1"))

    def test_default_output_dir_groups_artifacts_next_to_input(self):
        input_path = Path("D:/Documents/gmsl/IMX327LQR_LQR1_Flyer.pdf")
        self.assertEqual(
            Path("D:/Documents/gmsl/IMX327LQR_LQR1_Flyer.ocr"),
            ocr_files.default_output_dir(input_path),
        )

    def test_preflight_requires_expected_model(self):
        with patch.object(
            ocr_runtime,
            "request_json",
            side_effect=[{"status": "ok"}, {"data": [{"id": "PaddleOCR-VL-1.6-GGUF"}]}],
        ):
            self.assertEqual(
                "PaddleOCR-VL-1.6-GGUF",
                ocr_runtime.preflight_server("http://127.0.0.1:8088/v1"),
            )

    def test_save_results_and_normalize_in_official_order(self):
        with tempfile.TemporaryDirectory() as temporary_directory:
            saved = ocr_files.save_official_results(
                [FakeResult("First\n"), FakeResult("| A | B |\n| --- | --- |\n| 1 | 2 |\n")],
                Path(temporary_directory),
            )
            final, diagnostics = ocr_files.build_final_markdown([markdown_path for _, markdown_path in saved])
            self.assertEqual("First\n\n| A | B |\n| --- | --- |\n| 1 | 2 |\n", final)
            self.assertEqual([], diagnostics[1]["warnings"])

    def test_stream_saves_each_page_and_reports_progress(self):
        with tempfile.TemporaryDirectory() as temporary_directory:
            output = StringIO()
            source_batches = [(1, 2, Path("pages-0001-0002.pdf"), 2)]
            with patch.object(ocr_pages, "iter_document_batches", return_value=iter(source_batches)), redirect_stderr(output):
                saved = ocr_pages.stream_official_results(
                    FakePipeline([FakeResult("first\n", 2), FakeResult("second\n", 2)], batch_sizes=[2]),
                    Path("input.pdf"),
                    Path(temporary_directory),
                )
            self.assertEqual(2, len(saved))
            self.assertTrue(saved[0][0].is_file())
            self.assertTrue(saved[1][1].is_file())
            self.assertNotIn("正在解析", output.getvalue())
            self.assertNotIn("已完成第 1/2 页", output.getvalue())
            self.assertNotIn("预计剩余", output.getvalue())
            self.assertIn("已完成第 2/2 页", output.getvalue())

    def test_stream_resumes_after_valid_saved_pages(self):
        with tempfile.TemporaryDirectory() as temporary_directory:
            output = StringIO()
            output_dir = Path(temporary_directory)
            existing = ocr_files.save_official_result(FakeResult("first\n"), 1, output_dir)
            source_batches = [(2, 3, Path("pages-0002-0003.pdf"), 2)]
            checkpoints: list[tuple[int, int]] = []
            with patch.object(ocr_pages, "iter_document_batches", return_value=iter(source_batches)), redirect_stderr(output):
                saved = ocr_pages.stream_official_results(
                    FakePipeline([FakeResult("second\n"), FakeResult("third\n")], batch_sizes=[2]),
                    Path("input.pdf"),
                    output_dir,
                    saved_results=[existing],
                    on_result_saved=lambda current, total: checkpoints.append((len(current), total)),
                )
            self.assertEqual(3, len(saved))
            self.assertEqual([(2, 3), (3, 3)], checkpoints)
            self.assertNotIn("正在解析", output.getvalue())
            self.assertIn("已完成第 3/3 页", output.getvalue())

    def test_resumable_results_requires_complete_consecutive_checkpoint(self):
        with tempfile.TemporaryDirectory() as temporary_directory:
            output_dir = Path(temporary_directory)
            paths = {
                "manifest": output_dir / "input.ocr.manifest.json",
                "official_dir": output_dir / "input.official",
                "final_markdown": output_dir / "input.ocr.md",
            }
            first = ocr_files.save_official_result(FakeResult("first\n"), 1, paths["official_dir"])
            second = ocr_files.save_official_result(FakeResult("second\n"), 2, paths["official_dir"])
            ocr_files.write_json(
                paths["manifest"],
                {
                    "status": "in_progress",
                    "cache_key": "checkpoint-key",
                    "completed_pages": 2,
                    "official_artifacts": [
                        {"result_index": 1, "json": str(first[0]), "markdown": str(first[1])},
                        {"result_index": 2, "json": str(second[0]), "markdown": str(second[1])},
                    ],
                },
            )
            self.assertEqual([first, second], ocr_files.resumable_results(paths, "checkpoint-key"))

            malformed = json.loads(paths["manifest"].read_text(encoding="utf-8"))
            malformed["official_artifacts"][1]["result_index"] = 3
            ocr_files.write_json(paths["manifest"], malformed)
            self.assertEqual([], ocr_files.resumable_results(paths, "checkpoint-key"))

    def test_resumable_results_recovers_contiguous_files_after_manifest_prefix(self):
        with tempfile.TemporaryDirectory() as temporary_directory:
            output_dir = Path(temporary_directory)
            paths = {
                "manifest": output_dir / "input.ocr.manifest.json",
                "official_dir": output_dir / "input.official",
                "final_markdown": output_dir / "input.ocr.md",
            }
            first = ocr_files.save_official_result(FakeResult("first\n"), 1, paths["official_dir"])
            second = ocr_files.save_official_result(FakeResult("second\n"), 2, paths["official_dir"])
            ocr_files.write_json(
                paths["manifest"],
                {
                    "status": "in_progress",
                    "cache_key": "checkpoint-key",
                    "completed_pages": 1,
                    "total_pages": 2,
                    "official_artifacts": [
                        {"result_index": 1, "json": str(first[0]), "markdown": str(first[1])},
                    ],
                },
            )
            self.assertEqual([first, second], ocr_files.resumable_results(paths, "checkpoint-key"))

    def test_checkpoint_writes_partial_markdown_and_manifest(self):
        with tempfile.TemporaryDirectory() as temporary_directory:
            output_dir = Path(temporary_directory)
            paths = {
                "manifest": output_dir / "input.ocr.manifest.json",
                "official_dir": output_dir / "input.official",
                "final_markdown": output_dir / "input.ocr.md",
            }
            first = ocr_files.save_official_result(FakeResult("first page\n"), 1, paths["official_dir"])
            ocr_files.write_checkpoint(
                paths,
                [first],
                2,
                {
                    "input_path": Path("input.pdf"),
                    "input_hash": "hash",
                    "key": "checkpoint-key",
                    "model_id": "model",
                    "versions": {"paddleocr": "3.7.0"},
                    "hashes": {"gguf": "model-hash"},
                    "started_at": "2026-08-07T00:00:00+00:00",
                    "execution_seconds": 1.0,
                    "keep_diagnostics": False,
                },
            )
            manifest = json.loads(paths["manifest"].read_text(encoding="utf-8"))
            self.assertEqual("in_progress", manifest["status"])
            self.assertEqual(1, manifest["completed_pages"])
            self.assertEqual(2, manifest["total_pages"])
            self.assertEqual("first page\n", paths["final_markdown"].read_text(encoding="utf-8"))

    def test_formats_durations(self):
        self.assertEqual("00:01:05", ocr_pages.format_duration(65))
        self.assertEqual("01:01:01", ocr_pages.format_duration(3661))

    def test_page_batch_size_is_fixed_in_settings(self):
        self.assertEqual(5, PAGES_PER_BATCH)

    def test_interactive_progress_reuses_one_terminal_line(self):
        output = InteractiveBuffer()
        progress = ocr_pages.ProgressDisplay(output)
        progress.start_batch(1, 2, 2)
        progress.complete_page("done 1")
        progress.start_batch(2, 1, 2)
        progress.complete_page("done 2")
        progress.finish()
        self.assertEqual(0, output.getvalue().count("\x1b[2A"))
        self.assertIn("done 2", output.getvalue())

    def test_cache_key_changes_when_input_changes(self):
        common = ("input", "http://127.0.0.1:8088/v1", "PaddleOCR-VL-1.6", {"paddleocr": "3.7.0"}, {"gguf": "a", "mmproj": "b"})
        first = ocr_files.cache_key(common[0], common[1], False, common[2], common[3], common[4])
        second = ocr_files.cache_key("different-input", common[1], False, common[2], common[3], common[4])
        self.assertNotEqual(first, second)

    def test_cache_key_changes_when_diagnostics_change(self):
        common = ("input", "http://127.0.0.1:8088/v1", "auto", "PaddleOCR-VL-1.6", {"paddleocr": "3.7.0"}, {"gguf": "a", "mmproj": "b"})
        compact = ocr_files.cache_key(common[0], common[1], False, common[3], common[4], common[5])
        diagnostic = ocr_files.cache_key(common[0], common[1], True, common[3], common[4], common[5])
        self.assertNotEqual(compact, diagnostic)


if __name__ == "__main__":
    unittest.main()
