import unittest
from pathlib import Path

from markdown_images import rebase_markdown_images


class MarkdownImageTests(unittest.TestCase):
    def setUp(self):
        self.output_directory = Path("D:/output")
        self.source_directory = Path("D:/output/document.official")

    def test_rebases_html_image_to_aggregate_markdown_directory(self):
        markdown = '<div><img src="imgs/figure.jpg" alt="Image" /></div>'
        self.assertEqual(
            '<div><img src="document.official/imgs/figure.jpg" alt="Image" /></div>',
            rebase_markdown_images(markdown, self.source_directory, self.output_directory),
        )

    def test_rebases_markdown_image_and_preserves_title(self):
        markdown = '![Figure](imgs/figure.jpg "caption")'
        self.assertEqual(
            '![Figure](document.official/imgs/figure.jpg "caption")',
            rebase_markdown_images(markdown, self.source_directory, self.output_directory),
        )

    def test_rebases_image_path_and_preserves_query_and_fragment(self):
        markdown = '<img src="imgs/figure.jpg?width=200#preview" />'
        self.assertEqual(
            '<img src="document.official/imgs/figure.jpg?width=200#preview" />',
            rebase_markdown_images(markdown, self.source_directory, self.output_directory),
        )

    def test_keeps_external_and_absolute_image_sources(self):
        markdown = '<img src="https://example.test/figure.jpg" /><img src="C:\\figures\\figure.jpg" />'
        self.assertEqual(markdown, rebase_markdown_images(markdown, self.source_directory, self.output_directory))


if __name__ == "__main__":
    unittest.main()
