from __future__ import annotations

import json
import subprocess
import sys
import tempfile
import types
import unittest
from pathlib import Path
from unittest.mock import patch

import article_generator
import pipeline
import selector
from source import strip_frontmatter


class _FakeSelector:
    def __init__(self, model_id: str) -> None:
        self.model_id = model_id
        self.runtime = "fake"
        self.load_elapsed_s = 0.0
        self.runtime_session = object()

    def generate(self, prompt: str, max_tokens: int) -> str:
        return '[{"time_s": 0.5, "reason": "fixture visual", "confidence": 0.9}]'


class _FakeArticleGenerator:
    def __init__(self, model_id: str, runtime=None) -> None:
        self.model_id = model_id

    def write_article(self, transcript_path: Path, output_path: Path, max_tokens: int, overwrite: bool) -> str:
        body = "The same faithful article body for both knowledge choices.\n"
        output_path.write_text(body, encoding="utf-8")
        return body


class PipelineArticleTests(unittest.TestCase):
    def test_knowledge_only_changes_frontmatter_not_core_outputs(self) -> None:
        ffmpeg = pipeline.require_binary("ffmpeg")
        with tempfile.TemporaryDirectory() as temp:
            root = Path(temp)
            video = root / "fixture.mp4"
            subprocess.run(
                [
                    ffmpeg,
                    "-hide_banner",
                    "-loglevel",
                    "error",
                    "-y",
                    "-f",
                    "lavfi",
                    "-i",
                    "testsrc2=size=160x90:rate=25:duration=1",
                    "-f",
                    "lavfi",
                    "-i",
                    "sine=frequency=1000:duration=1",
                    "-shortest",
                    "-c:v",
                    "libx264",
                    "-pix_fmt",
                    "yuv420p",
                    "-c:a",
                    "aac",
                    str(video),
                ],
                check=True,
            )
            fake_whisper = types.SimpleNamespace(
                transcribe=lambda *args, **kwargs: {
                    "language": "en",
                    "segments": [{"id": 0, "start": 0.0, "end": 0.8, "text": "A visual fixture."}],
                }
            )
            def fake_extract_frames(ffmpeg_path, media_path, output_dir, points, offsets, duration):
                manifest = {
                    "source_video": str(media_path),
                    "duration_s": duration,
                    "offsets_s": list(offsets),
                    "points": [{**points[0], "frames": [{"path": "frames/fake.jpg"}]}],
                }
                (output_dir / "frames.json").write_text(json.dumps(manifest), encoding="utf-8")
                return manifest
            with patch.dict(sys.modules, {"mlx_whisper": fake_whisper}), patch.object(
                selector, "LocalSelector", _FakeSelector
            ), patch.object(article_generator, "ArticleGenerator", _FakeArticleGenerator), patch.object(
                pipeline, "extract_frames", side_effect=fake_extract_frames
            ):
                include_run = root / "include"
                exclude_run = root / "exclude"
                obsidian = root / "obsidian"
                self.assertEqual(
                    pipeline.main(
                        [
                            str(video),
                            "--output",
                            str(include_run),
                            "--knowledge",
                            "include",
                            "--obsidian-dir",
                            str(obsidian),
                        ]
                    ),
                    0,
                )
                self.assertEqual(
                    pipeline.main(
                        [
                            str(video),
                            "--output",
                            str(exclude_run),
                            "--knowledge",
                            "exclude",
                            "--obsidian-dir",
                            str(obsidian),
                        ]
                    ),
                    0,
                )

            include_article_initial = (include_run / "article.md").read_text(encoding="utf-8")

            with patch.object(
                selector,
                "LocalSelector",
                side_effect=AssertionError("validated selector cache should be reused"),
            ), patch.object(
                article_generator,
                "ArticleGenerator",
                side_effect=AssertionError("validated article cache should be reused"),
            ), patch.object(pipeline, "extract_frames", side_effect=fake_extract_frames):
                self.assertEqual(
                    pipeline.main(
                        [
                            str(video),
                            "--output",
                            str(include_run),
                            "--knowledge",
                            "exclude",
                            "--obsidian-dir",
                            str(obsidian),
                            "--force",
                        ]
                    ),
                    0,
                )

            include_article = (include_run / "article.md").read_text(encoding="utf-8")
            exclude_article = (exclude_run / "article.md").read_text(encoding="utf-8")
            self.assertNotEqual(include_article_initial, exclude_article)
            self.assertEqual(strip_frontmatter(include_article), strip_frontmatter(exclude_article))
            self.assertEqual(json.loads((include_run / "transcript.json").read_text())["segments"], json.loads((exclude_run / "transcript.json").read_text())["segments"])
            self.assertEqual(len(json.loads((include_run / "frames.json").read_text())["points"]), 1)
            self.assertEqual(len(json.loads((exclude_run / "frames.json").read_text())["points"]), 1)
            include_metadata = json.loads((include_run / "metadata.json").read_text())
            self.assertEqual(include_metadata["knowledge"], "exclude")
            self.assertIn("transcript_sha256", include_metadata["article"])
            self.assertEqual(json.loads((exclude_run / "metadata.json").read_text())["knowledge"], "exclude")
            mirrored = sorted(obsidian.glob("fixture*.md"))
            self.assertEqual(len(mirrored), 3)
            self.assertTrue(all("status: raw" in path.read_text(encoding="utf-8") for path in mirrored))
            self.assertTrue(all("status: processed" not in path.read_text(encoding="utf-8") for path in mirrored))


if __name__ == "__main__":
    unittest.main()
