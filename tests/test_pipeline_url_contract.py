from __future__ import annotations

import tempfile
import unittest
from pathlib import Path
from unittest.mock import patch

import pipeline
from source import parse_source


class UrlPipelineContractTests(unittest.TestCase):
    def test_url_run_name_metadata_and_force_cache_reuse(self) -> None:
        with tempfile.TemporaryDirectory() as temp:
            root = Path(temp) / "runs"
            source = parse_source("https://example.com/watch?id=abc123&title=中文")
            raw = {
                "id": "abc123",
                "title": "A / Visual: Demo",
                "webpage_url": "https://example.com/watch?id=abc123",
                "extractor_key": "Example",
                "uploader": "Author",
                "upload_date": "20260825",
            }
            probe = {
                "duration_s": 2.0,
                "container": "matroska,webm",
                "video_codec": "h264",
                "audio_codec": "opus",
                "streams": [],
            }

            def fake_download(url, output_dir, **kwargs):
                media = output_dir / "downloaded-video.mkv"
                media.write_bytes(b"media")
                return media, probe

            with patch("pipeline.fetch_metadata", return_value=raw), patch(
                "pipeline.download_video", side_effect=fake_download
            ), patch("pipeline.probe_media", return_value=probe):
                run, metadata, media, _ = pipeline._prepare_url_source(
                    source,
                    requested=None,
                    output_root=root,
                    force=False,
                    knowledge="include",
                    ytdlp="fake-yt-dlp",
                    ffprobe="fake-ffprobe",
                )
            self.assertIn("A _ Visual_ Demo-abc123", run.name)
            self.assertEqual(metadata["knowledge"], "include")
            self.assertEqual(media.name, "downloaded-video.mkv")
            self.assertTrue((run / "metadata.json").is_file())

            with patch("pipeline.fetch_metadata", return_value=raw), patch(
                "pipeline.download_video", side_effect=AssertionError("cached media must be reused")
            ), patch("pipeline.probe_media", return_value=probe):
                cached_run, cached_metadata, cached_media, _ = pipeline._prepare_url_source(
                    source,
                    requested=None,
                    output_root=root,
                    force=True,
                    knowledge="exclude",
                    ytdlp="fake-yt-dlp",
                    ffprobe="fake-ffprobe",
                )
            self.assertEqual(cached_run, run)
            self.assertEqual(cached_metadata["knowledge"], "exclude")
            self.assertEqual(cached_media, media)

            media.write_bytes(b"changed media")
            with patch("pipeline.fetch_metadata", return_value=raw), patch(
                "pipeline.download_video", side_effect=fake_download
            ) as download, patch("pipeline.probe_media", return_value=probe):
                refreshed_run, _, refreshed_media, _ = pipeline._prepare_url_source(
                    source,
                    requested=None,
                    output_root=root,
                    force=True,
                    knowledge="exclude",
                    ytdlp="fake-yt-dlp",
                    ffprobe="fake-ffprobe",
                )
            self.assertEqual(refreshed_run, run)
            self.assertEqual(refreshed_media, media)
            download.assert_called_once()

            changed_id = {**raw, "id": "different-id"}
            with patch("pipeline.fetch_metadata", return_value=changed_id), patch(
                "pipeline.download_video", side_effect=AssertionError("source ID mismatch must reject cache")
            ):
                with self.assertRaises(pipeline.PipelineFailure) as failure:
                    pipeline._prepare_url_source(
                        source,
                        requested=None,
                        output_root=root,
                        force=True,
                        knowledge="exclude",
                        ytdlp="fake-yt-dlp",
                        ffprobe="fake-ffprobe",
                    )
            self.assertEqual(failure.exception.stage, "Source Metadata")


if __name__ == "__main__":
    unittest.main()
