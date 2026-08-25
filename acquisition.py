#!/usr/bin/env python3
"""Small yt-dlp acquisition layer for E2M URL sources."""

from __future__ import annotations

import json
import math
import shutil
import subprocess
from dataclasses import dataclass
from pathlib import Path
from typing import Any

from source import is_http_url


VIDEO_FORMAT_SELECTOR = "bv*[height<=1080]+ba/b[height<=1080]"


@dataclass
class CompletedCommand:
    command: list[str]
    returncode: int
    stdout: str
    stderr: str


class AcquisitionError(RuntimeError):
    """An acquisition/probe failure with its real stderr preserved."""

    def __init__(self, stage: str, message: str, *, stderr: str = "") -> None:
        super().__init__(message)
        self.stage = stage
        self.stderr = stderr


def run_command(command: list[str]) -> CompletedCommand:
    result = subprocess.run(
        command,
        check=False,
        text=True,
        encoding="utf-8",
        errors="replace",
        capture_output=True,
    )
    return CompletedCommand(command, result.returncode, result.stdout, result.stderr)


def write_command_logs(output_dir: Path, prefix: str, completed: CompletedCommand) -> None:
    output_dir.mkdir(parents=True, exist_ok=True)
    (output_dir / f"{prefix}.stdout.log").write_text(completed.stdout, encoding="utf-8")
    (output_dir / f"{prefix}.stderr.log").write_text(completed.stderr, encoding="utf-8")


def _raise_if_failed(completed: CompletedCommand, stage: str) -> None:
    if completed.returncode == 0:
        return
    detail = (completed.stderr or completed.stdout).strip() or "无 stderr/stdout 输出"
    raise AcquisitionError(
        stage,
        f"外部命令失败（退出码 {completed.returncode}）：{detail}",
        stderr=completed.stderr,
    )


def require_binary(name: str) -> str:
    path = shutil.which(name)
    if path is None:
        raise AcquisitionError("Prerequisite", f"找不到 {name}，请先安装并确保它在 PATH 中")
    return path


def check_prerequisites() -> dict[str, str]:
    return {name: require_binary(name) for name in ("yt-dlp", "ffmpeg", "ffprobe")}


def _parse_json_output(stdout: str) -> dict[str, Any]:
    text = stdout.strip()
    if not text:
        raise AcquisitionError("Source Metadata", "yt-dlp 没有返回 metadata JSON")
    candidates = [text]
    for index, character in enumerate(text):
        if character != "{":
            continue
        try:
            value, _ = json.JSONDecoder().raw_decode(text[index:])
        except json.JSONDecodeError:
            continue
        if isinstance(value, dict):
            candidates.append(json.dumps(value, ensure_ascii=False))
    for candidate in candidates:
        try:
            payload = json.loads(candidate)
        except json.JSONDecodeError:
            continue
        if isinstance(payload, dict):
            return payload
    raise AcquisitionError("Source Metadata", "yt-dlp 成功但没有返回可解析的 metadata JSON")


def fetch_metadata(url: str, output_dir: Path, *, ytdlp: str = "yt-dlp") -> dict[str, Any]:
    if not is_http_url(url):
        raise AcquisitionError("Source Metadata", "只允许对 http/https URL 运行 yt-dlp")
    command = [ytdlp, "--no-playlist", "--dump-single-json", "--skip-download", url]
    completed = run_command(command)
    write_command_logs(output_dir, "metadata", completed)
    _raise_if_failed(completed, "Source Metadata")
    return _parse_json_output(completed.stdout)


def _media_candidates(output_dir: Path) -> list[Path]:
    ignored_suffixes = {".part", ".ytdl", ".json", ".log"}
    return sorted(
        path
        for path in output_dir.glob("downloaded-video.*")
        if path.is_file() and path.suffix.lower() not in ignored_suffixes
    )


def download_video(
    url: str,
    output_dir: Path,
    *,
    ytdlp: str = "yt-dlp",
    ffprobe: str = "ffprobe",
) -> tuple[Path, dict[str, Any]]:
    """Download one bounded video+audio media file and verify both streams."""

    if not is_http_url(url):
        raise AcquisitionError("Video Download", "只允许对 http/https URL 运行 yt-dlp")
    template = str(output_dir / "downloaded-video.%(ext)s")
    command = [
        ytdlp,
        "--no-playlist",
        "--format",
        VIDEO_FORMAT_SELECTOR,
        "--merge-output-format",
        "mkv",
        "--output",
        template,
        "--force-overwrites",
        "--no-part",
        url,
    ]
    completed = run_command(command)
    write_command_logs(output_dir, "media-download", completed)
    _raise_if_failed(completed, "Video Download")
    candidates = _media_candidates(output_dir)
    if not candidates:
        raise AcquisitionError("Video Download", "yt-dlp 成功但没有找到下载的媒体文件")
    media = candidates[-1]
    probe = probe_media(ffprobe, media, output_dir)
    return media, probe


def probe_media(ffprobe: str, media: Path, output_dir: Path) -> dict[str, Any]:
    command = [
        ffprobe,
        "-v",
        "error",
        "-show_entries",
        "format=duration,format_name:stream=index,codec_type,codec_name,channels,sample_rate,width,height",
        "-of",
        "json",
        str(media),
    ]
    completed = run_command(command)
    write_command_logs(output_dir, "media-probe", completed)
    _raise_if_failed(completed, "Video Download")
    try:
        payload = json.loads(completed.stdout)
        format_data = payload["format"]
        streams = payload["streams"]
        if not isinstance(format_data, dict) or not isinstance(streams, list):
            raise ValueError("format/streams 缺失")
        duration = float(format_data["duration"])
        if not math.isfinite(duration) or duration <= 0:
            raise ValueError("duration 无效")
    except (KeyError, TypeError, ValueError, json.JSONDecodeError) as exc:
        raise AcquisitionError("Video Download", f"ffprobe 返回的媒体 metadata 无效：{exc}") from exc

    normalized_streams: list[dict[str, Any]] = []
    has_video = False
    has_audio = False
    video_codec = None
    audio_codec = None
    for raw in streams:
        if not isinstance(raw, dict):
            continue
        codec_type = raw.get("codec_type")
        if codec_type not in {"video", "audio"}:
            continue
        item = {key: raw[key] for key in ("index", "codec_type", "codec_name", "channels", "sample_rate", "width", "height") if key in raw}
        normalized_streams.append(item)
        if codec_type == "video":
            has_video = True
            video_codec = raw.get("codec_name")
        if codec_type == "audio":
            has_audio = True
            audio_codec = raw.get("codec_name")
    if not has_video or not has_audio:
        missing = "video" if not has_video else "audio"
        raise AcquisitionError("Video Download", f"下载媒体缺少可用 {missing} stream，拒绝降级为 audio-only")
    return {
        "duration_s": duration,
        "container": format_data.get("format_name"),
        "video_codec": video_codec,
        "audio_codec": audio_codec,
        "streams": normalized_streams,
    }
