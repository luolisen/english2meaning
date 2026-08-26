from __future__ import annotations

import io
import tempfile
import unittest
from pathlib import Path
from unittest.mock import patch

import pipeline


class _InteractiveInput(io.StringIO):
    def isatty(self) -> bool:
        return True


class KnowledgeChoiceTests(unittest.TestCase):
    def test_noninteractive_defaults_to_exclude(self) -> None:
        stream = io.StringIO()
        with patch("pipeline.sys.stdin", stream), patch("pipeline.sys.stdout", new_callable=io.StringIO) as output:
            self.assertEqual(pipeline._resolve_knowledge(None), "exclude")
        self.assertIn("exclude", output.getvalue())

    def test_prompt_uses_plain_language(self) -> None:
        with patch("pipeline.sys.stdin", _InteractiveInput("n\n")), patch(
            "pipeline.sys.stdout", new_callable=io.StringIO
        ) as output:
            self.assertEqual(pipeline._resolve_knowledge(None), "exclude")
        self.assertIn("是否加入知识库？", output.getvalue())
        self.assertNotIn("MOC", output.getvalue())

    def test_interactive_cancel_happens_before_prerequisite_subprocess(self) -> None:
        with tempfile.TemporaryDirectory() as temp:
            video = Path(temp) / "input.mp4"
            video.write_bytes(b"fixture")
            stdin = _InteractiveInput("c\n")
            with patch("pipeline.sys.stdin", stdin), patch("pipeline.require_binary", side_effect=AssertionError("must not run")):
                result = pipeline.main([str(video)])
            self.assertEqual(result, 0)

    def test_cli_parser_rejects_invalid_knowledge(self) -> None:
        with self.assertRaises(SystemExit):
            pipeline.parse_args(["input.mp4", "--knowledge", "maybe"])

    def test_explicit_knowledge_does_not_prompt(self) -> None:
        with patch("pipeline.sys.stdin", _InteractiveInput("c\n")):
            self.assertEqual(pipeline._resolve_knowledge("include"), "include")


if __name__ == "__main__":
    unittest.main()
