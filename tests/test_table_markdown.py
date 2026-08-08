import unittest

from table_markdown import Table, TableCell, TableRow, normalize_markdown_tables, parse_table, render_table


class TableMarkdownTests(unittest.TestCase):
    def test_normalizes_pipe_table_and_escapes_cell_pipe(self):
        markdown, warnings = normalize_markdown_tables("| Name | Formula |\n| --- | :---: |\n| A | x \\| y |\n")
        self.assertEqual([], warnings)
        self.assertEqual("| Name | Formula |\n| --- | :---: |\n| A | x \\| y |\n", markdown)

    def test_accepts_empty_cells(self):
        table = parse_table(["| A | B |", "| --- | --- |", "| | value |"])
        self.assertEqual("| A | B |\n| --- | --- |\n|  | value |", render_table(table))

    def test_renders_newlines_and_escapes_pipes_in_cells(self):
        table = Table(
            header=TableRow((TableCell("Formula"), TableCell("Notes"))),
            rows=(TableRow((TableCell("x | y"), TableCell("first\nsecond"))),),
            alignments=("---", "---"),
        )
        self.assertEqual(
            "| Formula | Notes |\n| --- | --- |\n| x \\| y | first<br>second |",
            render_table(table),
        )

    def test_renders_literal_newline_escape_in_cells(self):
        table = Table(
            header=TableRow((TableCell("Notes"),)),
            rows=(TableRow((TableCell(r"first\nsecond"),)),),
            alignments=("---",),
        )
        self.assertEqual("| Notes |\n| --- |\n| first<br>second |", render_table(table))

    def test_renders_literal_newline_escape_in_html_table_cells(self):
        source = "<table><tr><td>first\\nsecond</td><td>third</td></tr></table>\n"
        markdown, warnings = normalize_markdown_tables(source)
        self.assertEqual("<table><tr><td>first<br>second</td><td>third</td></tr></table>\n", markdown)
        self.assertEqual([], warnings)

    def test_renders_simple_inline_math_as_plain_text(self):
        source = "2.9 $ \\mu $m (H) $ \\times $ 2.9 $ \\mu $m (V)\n"
        markdown, warnings = normalize_markdown_tables(source)
        self.assertEqual("2.9 μm (H) × 2.9 μm (V)\n", markdown)
        self.assertEqual([], warnings)

    def test_keeps_complex_inline_math_unchanged(self):
        source = "Formula: $ \\frac{a}{b} $\n"
        markdown, _ = normalize_markdown_tables(source)
        self.assertEqual(source, markdown)

    def test_renders_common_formula_commands_without_literal_dollars(self):
        source = "<table><tr><td>$ U_{N}=24VDC $</td><td>$ \\phi 12 $</td><td>$ I_{0} \\leqslant 0.8A $</td></tr></table>\n"
        markdown, warnings = normalize_markdown_tables(source)
        self.assertEqual(
            "<table><tr><td>U<sub>N</sub>=24VDC</td><td>φ 12</td><td>I<sub>0</sub> ≤ 0.8A</td></tr></table>\n",
            markdown,
        )
        self.assertEqual([], warnings)

    def test_renders_simple_formula_superscripts(self):
        markdown, warnings = normalize_markdown_tables("Area: $ 2.9mm^{2} $\n")
        self.assertEqual("Area: 2.9mm<sup>2</sup>\n", markdown)
        self.assertEqual([], warnings)

    def test_renders_merged_cell_anchor_with_empty_placeholder(self):
        table = Table(
            header=TableRow((TableCell("A"), TableCell("B"))),
            rows=(TableRow((TableCell("Merged anchor"), TableCell(""))),),
            alignments=("---", "---"),
        )
        self.assertEqual(
            "| A | B |\n| --- | --- |\n| Merged anchor |  |",
            render_table(table),
        )

    def test_auto_mode_keeps_malformed_table_and_reports_it(self):
        original = "| A | B |\n| --- | --- |\n| one |\n"
        markdown, warnings = normalize_markdown_tables(original)
        self.assertEqual(original, markdown)
        self.assertEqual(1, len(warnings))

    def test_ignores_pipe_text_in_code_fence(self):
        original = "```text\n| not | a table |\n| --- | --- |\n```\n"
        markdown, warnings = normalize_markdown_tables(original)
        self.assertEqual(original, markdown)
        self.assertEqual([], warnings)


if __name__ == "__main__":
    unittest.main()
