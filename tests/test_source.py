from __future__ import annotations

import tempfile
import unittest
from unittest.mock import patch
from pathlib import Path

import yaml

from source import (
    SOURCE_METADATA_SCHEMA,
    SourceError,
    add_frontmatter,
    build_frontmatter,
    build_source_metadata,
    parse_source,
    source_cache_matches,
    strip_frontmatter,
)


class SourceContractTests(unittest.TestCase):
    @staticmethod
    def parse_header(frontmatter: str) -> dict:
        lines = frontmatter.splitlines()
        return yaml.safe_load("\n".join(lines[1:-1]))

    def test_local_source_uses_fingerprint_and_minimal_frontmatter(self) -> None:
        with tempfile.TemporaryDirectory() as temp:
            video = Path(temp) / "中文: demo video.mkv"
            video.write_bytes(b"video")
            source = parse_source(video)
            metadata = build_source_metadata(source, knowledge="exclude", created=__import__("datetime").date(2026, 8, 25))
            self.assertEqual(metadata["schema"], SOURCE_METADATA_SCHEMA)
            self.assertTrue(source_cache_matches(metadata, source))
            frontmatter = build_frontmatter(metadata)
            parsed = self.parse_header(frontmatter)
            self.assertEqual(parsed["knowledge"], "exclude")
            self.assertEqual(parsed["status"], "raw")
            self.assertNotIn(str(video), frontmatter)
            self.assertNotIn("platform", parsed)

            video.write_bytes(b"changed content")
            self.assertFalse(source_cache_matches(metadata, source))

    def test_url_frontmatter_allowlists_real_metadata(self) -> None:
        source = parse_source("https://example.com/watch?id=abc%20中文&list=ignore")
        metadata = build_source_metadata(
            source,
            knowledge="include",
            yt_dlp_metadata={
                "id": "abc123",
                "title": 'A "faithful" title: demo',
                "webpage_url": "https://www.youtube.com/watch?v=abc123",
                "extractor_key": "Youtube",
                "uploader": "Author",
                "upload_date": "20260825",
                "private_path": "/Users/alan/private",
            },
        )
        parsed = self.parse_header(build_frontmatter(metadata))
        self.assertEqual(parsed["knowledge"], "include")
        self.assertEqual(parsed["platform"], "youtube")
        self.assertEqual(parsed["source_id"], "abc123")
        self.assertEqual(parsed["source_title"], 'A "faithful" title: demo')
        self.assertEqual(parsed["published"].isoformat(), "2026-08-25")
        self.assertNotIn("private_path", parsed)
        self.assertNotIn("/Users/alan", build_frontmatter(metadata))

        body = "The source body stays exactly the same.\n"
        self.assertEqual(strip_frontmatter(add_frontmatter(body, metadata)), body)

    def test_input_classification_is_strict(self) -> None:
        self.assertEqual(parse_source("https://example.com/a").kind, "url")
        self.assertEqual(parse_source("HTTP://example.com/a").kind, "url")
        with self.assertRaises(SourceError):
            parse_source("ftp://example.com/a")
        with self.assertRaises(SourceError):
            parse_source("not-an-existing-local-file")

    def test_knowledge_is_strict(self) -> None:
        with self.assertRaises(SourceError):
            build_source_metadata(parse_source("https://example.com/a"), knowledge="maybe")

    def test_obsidian_directory_precedence(self) -> None:
        from source import default_obsidian_dir

        with tempfile.TemporaryDirectory() as temp:
            configured = Path(temp) / "env"
            explicit = Path(temp) / "explicit"
            with patch.dict("os.environ", {"E2M_OBSIDIAN_DIR": str(configured)}, clear=False):
                self.assertEqual(default_obsidian_dir(), configured.resolve())
                self.assertEqual(default_obsidian_dir(explicit), explicit.resolve())


if __name__ == "__main__":
    unittest.main()
