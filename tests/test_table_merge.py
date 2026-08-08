import unittest

from table_merge import merge_cross_page_tables


class TableMergeTests(unittest.TestCase):
    def test_merges_adjacent_html_fragments_and_drops_repeated_header(self):
        first = "<table><tr><td>A</td><td>B</td></tr><tr><td>1</td><td>2</td></tr></table>\n"
        second = "<table><tr><td>A</td><td>B</td></tr><tr><td>3</td><td>4</td></tr></table>\n"
        merged, records = merge_cross_page_tables([first, second])
        self.assertEqual(1, merged.count("<table"))
        self.assertEqual(1, merged.count("<td>A</td><td>B</td>"))
        self.assertEqual([{"previous_page": 1, "next_page": 2, "format": "html"}], records)

    def test_merges_adjacent_gfm_fragments(self):
        first = "| A | B |\n| --- | --- |\n| 1 | 2 |\n"
        second = "| A | B |\n| --- | --- |\n| 3 | 4 |\n"
        merged, records = merge_cross_page_tables([first, second])
        self.assertEqual("| A | B |\n| --- | --- |\n| 1 | 2 |\n| 3 | 4 |\n", merged)
        self.assertEqual(1, len(records))

    def test_merges_three_page_chain(self):
        pages = [
            "<table><tr><td>A</td></tr><tr><td>1</td></tr></table>\n",
            "<table><tr><td>A</td></tr><tr><td>2</td></tr></table>\n",
            "<table><tr><td>A</td></tr><tr><td>3</td></tr></table>\n",
        ]
        merged, records = merge_cross_page_tables(pages)
        self.assertEqual(1, merged.count("<table"))
        self.assertEqual(2, len(records))

    def test_keeps_incompatible_fragments_separate(self):
        first = "<table><tr><td>A</td><td>B</td></tr><tr><td>1</td><td>2</td></tr></table>\n"
        second = "<table><tr><td>A</td><td>B</td><td>C</td></tr><tr><td>3</td><td>4</td><td>5</td></tr></table>\n"
        merged, records = merge_cross_page_tables([first, second])
        self.assertEqual(2, merged.count("<table"))
        self.assertEqual([], records)

    def test_merges_html_fragment_after_continuation_label(self):
        first = "<table><tr><td>A</td></tr><tr><td>1</td></tr></table>\n"
        second = '<div style="text-align: center;">表2(续)</div>\n\n<table><tr><td>A</td></tr><tr><td>2</td></tr></table>\n'
        merged, records = merge_cross_page_tables([first, second])
        self.assertEqual(1, merged.count("<table"))
        self.assertNotIn("表2(续)", merged)
        self.assertEqual(1, len(records))

    def test_merges_after_repeated_header_and_continuation_label(self):
        first = "<table><tr><td>A</td></tr><tr><td>1</td></tr></table>\n"
        second = '<div>GJB 8118-2013</div>\n<div>表2（续）</div>\n<table><tr><td>A</td></tr><tr><td>2</td></tr></table>\n'
        merged, records = merge_cross_page_tables([first, second])
        self.assertEqual(1, merged.count("<table"))
        self.assertNotIn("GJB 8118-2013", merged)
        self.assertEqual(1, len(records))

    def test_keeps_unrelated_prefix_separate(self):
        first = "<table><tr><td>A</td></tr><tr><td>1</td></tr></table>\n"
        second = '<div>普通正文</div>\n<table><tr><td>A</td></tr><tr><td>2</td></tr></table>\n'
        merged, records = merge_cross_page_tables([first, second])
        self.assertEqual(2, merged.count("<table"))
        self.assertEqual([], records)


if __name__ == "__main__":
    unittest.main()
