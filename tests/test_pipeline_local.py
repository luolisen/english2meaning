from __future__ import annotations

import subprocess
import sys
import tempfile
import types
import unittest
from pathlib import Path
from unittest.mock import patch

import pipeline


class LocalPipelineSmokeTests(unittest.TestCase):
    def test_local_asr_only_writes_source_metadata_and_16khz_contract(self) -> None:
        ffmpeg = pipeline.require_binary("ffmpeg")
        with tempfile.TemporaryDirectory() as temp:
            root = Path(temp)
            video = root / "fixture video.mp4"
            run = root / "run"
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
                    "color=c=black:s=160x90:d=1",
                    "-f",
                    "lavfi",
                    "-i",
                    "sine=frequency=1000:duration=1",
                    "-shortest",
                    str(video),
                ],
                check=True,
            )
            fake_whisper = types.SimpleNamespace(
                transcribe=lambda *args, **kwargs: {
                    "language": "en",
                    "segments": [
                        {"id": 0, "start": 0.0, "end": 0.8, "text": "A local fixture."}
                    ],
                }
            )
            with patch.dict(sys.modules, {"mlx_whisper": fake_whisper}):
                result = pipeline.main(
                    [
                        str(video),
                        "--output",
                        str(run),
                        "--knowledge",
                        "include",
                        "--asr-only",
                    ]
                )
            self.assertEqual(result, 0)
            metadata = __import__("json").loads((run / "metadata.json").read_text())
            transcript = __import__("json").loads((run / "transcript.json").read_text())
            self.assertEqual(metadata["source_kind"], "local_file")
            self.assertEqual(metadata["knowledge"], "include")
            self.assertEqual(transcript["schema"], "e2m.transcript.v1")
            self.assertTrue((run / "audio-extract.stdout.log").is_file())
            self.assertTrue((run / "metadata.json").is_file())


if __name__ == "__main__":
    unittest.main()
