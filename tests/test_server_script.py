import unittest
from unittest.mock import patch

from start_paddleocr_vl_server import is_llama_server, server_arguments


class ServerScriptTests(unittest.TestCase):
    def test_builds_fixed_llama_server_arguments(self):
        arguments = server_arguments("model.gguf", "project.gguf", 8088, "all", 8192)
        self.assertEqual(
            [
                "--model", "model.gguf", "--mmproj", "project.gguf", "--host", "127.0.0.1", "--port", "8088",
                "--gpu-layers", "all", "--mmproj-offload", "--ctx-size", "8192", "--temp", "0", "--flash-attn", "auto", "--no-webui",
            ],
            arguments,
        )

    def test_identifies_llama_server_name(self):
        with patch("start_paddleocr_vl_server.process_name", return_value="llama-server.exe"):
            self.assertTrue(is_llama_server(123))
        with patch("start_paddleocr_vl_server.process_name", return_value="python.exe"):
            self.assertFalse(is_llama_server(123))


if __name__ == "__main__":
    unittest.main()
