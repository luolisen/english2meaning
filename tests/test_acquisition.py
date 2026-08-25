from __future__ import annotations

import json
import tempfile
import unittest
from pathlib import Path
from unittest.mock import patch

from acquisition import AcquisitionError, download_video, fetch_metadata


class AcquisitionTests(unittest.TestCase):
    def test_metadata_success_writes_real_logs_and_uses_argument_array(self) -> None:
        with tempfile.TemporaryDirectory() as temp:
            output = Path(temp)
            url = "https://example.com/watch?v=中文;touch-do-not-run"
            completed = __import__("subprocess").CompletedProcess(
                ["fake-yt-dlp"], 0, json.dumps({"id": "abc", "title": "Demo"}), "warning\n"
            )
            with patch("acquisition.subprocess.run", return_value=completed) as run:
                metadata = fetch_metadata(url, output, ytdlp="fake-yt-dlp")
            command = run.call_args.args[0]
            self.assertIsInstance(command, list)
            self.assertIn("--no-playlist", command)
            self.assertIn("--dump-single-json", command)
            self.assertIn("--skip-download", command)
            self.assertEqual(command[-1], url)
            self.assertEqual(metadata["id"], "abc")
            self.assertEqual((output / "metadata.stdout.log").read_text(), completed.stdout)
            self.assertEqual((output / "metadata.stderr.log").read_text(), completed.stderr)

    def test_metadata_failure_keeps_stderr(self) -> None:
        with tempfile.TemporaryDirectory() as temp:
            output = Path(temp)
            completed = __import__("subprocess").CompletedProcess(
                ["fake-yt-dlp"], 1, "", "extractor failed\n"
            )
            with patch("acquisition.subprocess.run", return_value=completed):
                with self.assertRaises(AcquisitionError) as context:
                    fetch_metadata("https://example.com/video", output, ytdlp="fake-yt-dlp")
            self.assertEqual(context.exception.stage, "Source Metadata")
            self.assertIn("extractor failed", (output / "metadata.stderr.log").read_text())

    def test_download_requires_video_and_audio_and_preserves_url_argument(self) -> None:
        with tempfile.TemporaryDirectory() as temp:
            output = Path(temp)
            url = "https://example.com/video?title=中文&x=quote%22"

            def fake_run(command, **kwargs):
                import subprocess

                if command[0] == "fake-yt-dlp":
                    (output / "downloaded-video.mkv").write_bytes(b"media")
                    return subprocess.CompletedProcess(command, 0, "downloaded\n", "")
                probe = {
                    "format": {"duration": "12.5", "format_name": "matroska,webm"},
                    "streams": [
                        {"index": 0, "codec_type": "video", "codec_name": "h264", "width": 1280},
                        {"index": 1, "codec_type": "audio", "codec_name": "opus", "channels": 2},
                    ],
                }
                return subprocess.CompletedProcess(command, 0, json.dumps(probe), "")

            with patch("acquisition.subprocess.run", side_effect=fake_run) as run:
                media, probe = download_video(url, output, ytdlp="fake-yt-dlp", ffprobe="fake-ffprobe")
            self.assertEqual(media.name, "downloaded-video.mkv")
            self.assertEqual(probe["video_codec"], "h264")
            command = run.call_args_list[0].args[0]
            self.assertIsInstance(command, list)
            self.assertIn("--no-playlist", command)
            self.assertIn("--merge-output-format", command)
            self.assertEqual(command[-1], url)

    def test_download_rejects_audio_only_result(self) -> None:
        with tempfile.TemporaryDirectory() as temp:
            output = Path(temp)

            def fake_run(command, **kwargs):
                import subprocess

                if command[0] == "fake-yt-dlp":
                    (output / "downloaded-video.mkv").write_bytes(b"audio-only")
                    return subprocess.CompletedProcess(command, 0, "", "")
                probe = {"format": {"duration": "1"}, "streams": [{"codec_type": "audio"}]}
                return subprocess.CompletedProcess(command, 0, json.dumps(probe), "")

            with patch("acquisition.subprocess.run", side_effect=fake_run):
                with self.assertRaises(AcquisitionError) as context:
                    download_video("https://example.com/video", output, ytdlp="fake-yt-dlp", ffprobe="fake-ffprobe")
            self.assertEqual(context.exception.stage, "Video Download")
            self.assertIn("video", str(context.exception))


if __name__ == "__main__":
    unittest.main()
