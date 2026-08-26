from __future__ import annotations

import tempfile
import unittest
from pathlib import Path

from pipeline import mirror_article


class MirrorTests(unittest.TestCase):
    def test_same_title_never_overwrites(self) -> None:
        with tempfile.TemporaryDirectory() as temp:
            root = Path(temp)
            article = root / "article.md"
            article.write_text("body\n", encoding="utf-8")
            target = root / "obsidian"
            metadata = {"title": "Same: Title", "source_kind": "url", "source_id": "abc"}
            first = mirror_article(article, target_dir=target, metadata=metadata)
            second = mirror_article(article, target_dir=target, metadata=metadata)
            third = mirror_article(article, target_dir=target, metadata=metadata)
            self.assertEqual(first.name, "Same_ Title.md")
            self.assertEqual(second.name, "Same_ Title (2).md")
            self.assertEqual(third.name, "Same_ Title (3).md")
            self.assertEqual(first.read_text(encoding="utf-8"), second.read_text(encoding="utf-8"))

    def test_target_failure_is_reportable(self) -> None:
        with tempfile.TemporaryDirectory() as temp:
            root = Path(temp)
            article = root / "article.md"
            article.write_text("body\n", encoding="utf-8")
            target_file = root / "not-a-directory"
            target_file.write_text("x", encoding="utf-8")
            with self.assertRaises(OSError):
                mirror_article(article, target_dir=target_file, metadata={"title": "Title"})


if __name__ == "__main__":
    unittest.main()
