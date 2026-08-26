#!/usr/bin/env python3
"""Minimal Video -> ASR -> local visual selector -> frames pipeline.

The existing manual points JSON flow remains compatible. With no ``--points``
argument, the default path now runs one local MLX-LM selector and writes the
same points contract before extracting frames.
"""

from __future__ import annotations

import argparse
import datetime as dt
import hashlib
import json
import math
import os
import shutil
import subprocess
import sys
import time
from pathlib import Path
from typing import Any

from acquisition import (
    AcquisitionError,
    check_prerequisites,
    download_video,
    fetch_metadata,
    probe_media,
    require_binary as require_acquisition_binary,
)
from source import (
    ARTICLE_SCHEMA,
    POINTS_SCHEMA,
    SELECTOR_SCHEMA,
    TRANSCRIPT_SCHEMA,
    DEFAULT_OBSIDIAN_DIR,
    KnowledgeCancelled,
    SourceError,
    SourceInput,
    add_frontmatter,
    build_source_metadata,
    default_obsidian_dir,
    file_fingerprint,
    load_metadata,
    parse_source,
    safe_filename,
    source_cache_matches,
    source_run_name,
    strip_frontmatter,
    validate_knowledge,
    write_metadata,
)


DEFAULT_MODEL = "mlx-community/whisper-large-v3-turbo"
DEFAULT_SELECTOR_MODEL = "mlx-community/Qwen3-4B-Instruct-2507-4bit"
MAX_VISUAL_POINTS = 8
DEFAULT_SELECTOR_MAX_TOKENS = 512
DEFAULT_ARTICLE_MAX_TOKENS = 1536
OBSIDIAN_MIRROR_DIR = DEFAULT_OBSIDIAN_DIR


class PipelineFailure(RuntimeError):
    """A stage-scoped failure that can be written into the current run."""

    def __init__(self, stage: str, message: str, *, run_dir: Path | None = None, stderr: str = "") -> None:
        super().__init__(message)
        self.stage = stage
        self.run_dir = run_dir
        self.stderr = stderr


def run_command(command: list[str]) -> subprocess.CompletedProcess[str]:
    return subprocess.run(command, check=True, text=True, capture_output=True)


def run_logged_command(
    command: list[str],
    *,
    output_dir: Path,
    log_prefix: str,
    stage: str,
) -> subprocess.CompletedProcess[str]:
    result = subprocess.run(
        command,
        check=False,
        text=True,
        encoding="utf-8",
        errors="replace",
        capture_output=True,
    )
    output_dir.mkdir(parents=True, exist_ok=True)
    (output_dir / f"{log_prefix}.stdout.log").write_text(result.stdout, encoding="utf-8")
    (output_dir / f"{log_prefix}.stderr.log").write_text(result.stderr, encoding="utf-8")
    if result.returncode != 0:
        detail = (result.stderr or result.stdout).strip() or "无 stderr/stdout 输出"
        raise PipelineFailure(
            stage,
            f"外部命令失败（退出码 {result.returncode}）：{detail}",
            run_dir=output_dir,
            stderr=result.stderr,
        )
    return result


def require_binary(name: str) -> str:
    path = shutil.which(name)
    if path is None:
        raise SystemExit(
            f"找不到 {name}。请先确认它在 PATH 中；macOS 可执行：brew install ffmpeg"
        )
    return path


def probe_duration(ffprobe: str, video: Path) -> float:
    result = run_command(
        [
            ffprobe,
            "-v",
            "error",
            "-show_entries",
            "format=duration",
            "-of",
            "default=noprint_wrappers=1:nokey=1",
            str(video),
        ]
    )
    try:
        duration = float(result.stdout.strip())
    except ValueError as exc:
        raise SystemExit(f"无法从 ffprobe 读取视频时长：{video}") from exc
    if not math.isfinite(duration) or duration <= 0:
        raise SystemExit(f"视频时长无效：{duration!r}")
    return duration


def extract_audio(ffmpeg: str, video: Path, audio: Path, output_dir: Path | None = None) -> None:
    command = [
        ffmpeg,
        "-hide_banner",
        "-loglevel",
        "error",
        "-y",
        "-i",
        str(video),
        "-vn",
        "-ac",
        "1",
        "-ar",
        "16000",
        "-c:a",
        "pcm_s16le",
        str(audio),
    ]
    if output_dir is None:
        run_command(command)
    else:
        run_logged_command(
            command,
            output_dir=output_dir,
            log_prefix="audio-extract",
            stage="Audio",
        )


def as_float(value: Any, field: str) -> float:
    if isinstance(value, bool):
        raise ValueError(f"{field} 必须是数字")
    try:
        result = float(value)
    except (TypeError, ValueError) as exc:
        raise ValueError(f"{field} 必须是数字") from exc
    if not math.isfinite(result):
        raise ValueError(f"{field} 必须是有限数字")
    return result


def normalize_word(word: dict[str, Any]) -> dict[str, Any]:
    item: dict[str, Any] = {
        "word": str(word.get("word", "")),
        "start": as_float(word.get("start", 0.0), "word.start"),
        "end": as_float(word.get("end", 0.0), "word.end"),
    }
    if word.get("probability") is not None:
        item["probability"] = as_float(word["probability"], "word.probability")
    return item


def normalize_segments(result: dict[str, Any]) -> list[dict[str, Any]]:
    segments: list[dict[str, Any]] = []
    for index, raw in enumerate(result.get("segments", [])):
        segment: dict[str, Any] = {
            "id": int(raw.get("id", index)),
            "start": as_float(raw.get("start", 0.0), "segment.start"),
            "end": as_float(raw.get("end", 0.0), "segment.end"),
            "text": str(raw.get("text", "")).strip(),
        }
        words = raw.get("words")
        if isinstance(words, list):
            segment["words"] = [normalize_word(word) for word in words]
        segments.append(segment)
    return segments


def write_transcript_text(path: Path, segments: list[dict[str, Any]]) -> None:
    lines = [
        f"[{segment['start']:08.2f} -> {segment['end']:08.2f}] {segment['text']}"
        for segment in segments
        if segment["text"]
    ]
    path.write_text("\n".join(lines) + "\n", encoding="utf-8")


def write_selection_prompt(
    path: Path,
    video: Path,
    duration: float,
    segments: list[dict[str, Any]],
) -> None:
    transcript_lines = [
        f"- [start_s={s['start']:.2f}, end_s={s['end']:.2f}] {s['text']}"
        for s in segments
        if s["text"]
    ]
    content = f"""# English2Meaning visual-point selection

Input video: `{video}`
Duration: `{duration:.3f}` seconds

Choose at most {MAX_VISUAL_POINTS} moments where the spoken transcript alone is
unlikely to recover important visual information. Prefer charts, diagrams,
screen/UI changes, code, slides, maps, drop-down menus, interfaces, logos, or
explicit references such as \"as you can see\", \"on the left\", or \"this shows\".
Treat those concrete visual terms as strong cues. Do not select ordinary narration just because it is
interesting. Use the numeric seconds printed in the transcript; do not convert
them to MM:SS. Use the time inside the relevant transcript segment; the local
script will extract frames at that time minus 2 seconds, at that time, and plus
2 seconds. Read the entire transcript before answering and do not stop after
the first point. A visual point needs a concrete on-screen artifact or visual
transition that spoken words do not fully recover; abstract explanations and
general narration are not enough. When a segment introduces a concrete visual
object, prefer that segment's `start_s`.

Return only a JSON array. Every item must use this exact shape:

```json
[
  {{"time_s": 72.84, "reason": "The API waiter diagram is likely visible.", "confidence": 0.9}}
]
```

`time_s` must be between 0 and {duration:.3f}. `confidence` is optional and
must be between 0 and 1. If no visual point is justified, return `[]`.

## Timestamped transcript (all times are numeric seconds)

""" + "\n".join(transcript_lines) + "\n"
    path.write_text(content, encoding="utf-8")


def normalize_points(raw: Any, duration: float) -> list[dict[str, Any]]:
    if isinstance(raw, dict):
        raw = raw.get("points")
    if not isinstance(raw, list):
        raise ValueError("visual points JSON 必须是数组，或包含 points 数组的对象")
    if len(raw) > MAX_VISUAL_POINTS:
        raise ValueError(f"visual points 最多 {MAX_VISUAL_POINTS} 个")

    points: list[dict[str, Any]] = []
    for index, item in enumerate(raw):
        if not isinstance(item, dict):
            raise ValueError(f"第 {index + 1} 个 visual point 不是对象")
        try:
            time_s = as_float(item.get("time_s"), f"points[{index}].time_s")
        except ValueError as exc:
            raise ValueError(str(exc)) from exc
        if time_s < 0 or time_s > duration:
            raise ValueError(
                f"points[{index}].time_s={time_s} 超出视频范围 0..{duration:.3f}"
            )
        point: dict[str, Any] = {"time_s": time_s}
        if item.get("reason") is not None:
            point["reason"] = str(item["reason"])
        if item.get("confidence") is not None:
            try:
                confidence = as_float(item["confidence"], f"points[{index}].confidence")
            except ValueError as exc:
                raise ValueError(str(exc)) from exc
            if not 0 <= confidence <= 1:
                raise ValueError(f"points[{index}].confidence 必须在 0..1 之间")
            point["confidence"] = confidence
        points.append(point)
    return sorted(points, key=lambda point: point["time_s"])


def load_points(path: Path, duration: float) -> list[dict[str, Any]]:
    try:
        raw = json.loads(path.read_text(encoding="utf-8"))
    except (OSError, json.JSONDecodeError) as exc:
        raise SystemExit(f"无法读取 visual points JSON：{path}: {exc}") from exc
    try:
        return normalize_points(raw, duration)
    except ValueError as exc:
        raise SystemExit(str(exc)) from exc


def parse_offsets(value: str) -> tuple[float, ...]:
    try:
        offsets = tuple(float(part.strip()) for part in value.split(",") if part.strip())
    except ValueError as exc:
        raise SystemExit("--offsets 必须是逗号分隔的数字，例如 -2,0,2") from exc
    if not offsets:
        raise SystemExit("--offsets 不能为空")
    if any(not math.isfinite(offset) for offset in offsets):
        raise SystemExit("--offsets 只能包含有限数字")
    return offsets


def frame_tag(offset: float) -> str:
    sign = "p" if offset >= 0 else "m"
    magnitude = f"{abs(offset):.2f}".replace(".", "p")
    return f"{sign}{magnitude}s"


def extract_frames(
    ffmpeg: str,
    video: Path,
    output_dir: Path,
    points: list[dict[str, Any]],
    offsets: tuple[float, ...],
    duration: float,
) -> dict[str, Any]:
    frames_dir = output_dir / "frames"
    frames_dir.mkdir(parents=True, exist_ok=True)
    manifest_points: list[dict[str, Any]] = []

    for point_index, point in enumerate(points, start=1):
        time_s = point["time_s"]
        frame_items: list[dict[str, Any]] = []
        for offset in offsets:
            requested_time = time_s + offset
            actual_time = min(max(requested_time, 0.0), duration)
            filename = (
                f"point-{point_index:02d}_at-{time_s:07.2f}_"
                f"offset-{frame_tag(offset)}.jpg"
            )
            target = frames_dir / filename
            run_logged_command(
                [
                    ffmpeg,
                    "-hide_banner",
                    "-loglevel",
                    "error",
                    "-y",
                    "-ss",
                    f"{actual_time:.3f}",
                    "-i",
                    str(video),
                    "-frames:v",
                    "1",
                    "-q:v",
                    "2",
                    str(target),
                ],
                output_dir=output_dir,
                log_prefix=f"frame-{point_index:02d}-{frame_tag(offset)}",
                stage="Frames",
            )
            frame_items.append(
                {
                    "offset_s": offset,
                    "requested_time_s": requested_time,
                    "actual_time_s": actual_time,
                    "path": str(target.relative_to(output_dir)),
                }
            )
        manifest_points.append({**point, "frames": frame_items})

    manifest = {
        "source_video": str(video),
        "duration_s": duration,
        "offsets_s": list(offsets),
        "points": manifest_points,
    }
    (output_dir / "frames.json").write_text(
        json.dumps(manifest, ensure_ascii=False, indent=2) + "\n", encoding="utf-8"
    )
    return manifest


def mirror_article(
    article: Path,
    video: Path | None = None,
    target_dir: Path = OBSIDIAN_MIRROR_DIR,
    metadata: dict[str, Any] | None = None,
) -> Path:
    """Copy article.md to Sources/E2M without overwriting an existing note."""

    target_dir.mkdir(parents=True, exist_ok=True)
    stem = str((metadata or {}).get("title") or (video.stem if video else "video"))
    stem = safe_filename(stem)
    suffix = 1
    while True:
        filename = f"{stem}.md" if suffix == 1 else f"{stem} ({suffix}).md"
        target = target_dir / filename
        try:
            with article.open("rb") as source, target.open("xb") as destination:
                shutil.copyfileobj(source, destination)
        except FileExistsError:
            suffix += 1
            continue
        return target


def write_bundle(
    path: Path,
    transcript: dict[str, Any],
    manifest: dict[str, Any] | None,
    selector: dict[str, Any] | None = None,
    article: Path | None = None,
    metadata: dict[str, Any] | None = None,
) -> None:
    lines = [
        "# English2Meaning analysis bundle",
        "",
        f"- Source video: `{transcript['source_video']}`",
        f"- Audio: `{transcript['audio_file']}`",
        f"- ASR model: `{transcript['model']}`",
        f"- Duration: `{transcript['duration_s']:.3f}` seconds",
        f"- Knowledge: `{metadata.get('knowledge')}`" if metadata else "",
        "",
        "## Files",
        "",
        "- `transcript.txt`: readable timestamped transcript",
        "- `transcript.json`: segment and word timestamps",
        "- `visual_selection_prompt.md`: the visual-point selection contract",
    ]
    if article is not None:
        lines.append("- `article.md`: faithful English reading article")
    if selector is not None:
        lines.extend(
            [
                "- `visual-points.json`: validated points returned by the local selector",
                "- `selector.json`: selector model and timing metadata",
            ]
        )
    if manifest is None:
        lines.extend(
            [
                "",
                "No frames were extracted in this run.",
            ]
        )
    else:
        lines.extend(["", "- `frames.json`: selected points and extracted frame paths"])
        for point in manifest["points"]:
            reason = f" — {point['reason']}" if point.get("reason") else ""
            lines.append(
                f"- point `{point['time_s']:.2f}s`{reason}: "
                + ", ".join(frame["path"] for frame in point["frames"])
            )
    path.write_text("\n".join(lines) + "\n", encoding="utf-8")


def build_output_dir(video: Path, requested: Path | None) -> Path:
    if requested is not None:
        return requested.expanduser().resolve()
    stamp = dt.datetime.now().strftime("%Y%m%d-%H%M%S")
    return (Path.cwd() / "runs" / f"{video.stem}-{stamp}").resolve()


def _is_nonempty(path: Path) -> bool:
    return path.exists() and any(path.iterdir())


def _record_failure(run_dir: Path | None, failure: PipelineFailure) -> None:
    if run_dir is None:
        return
    try:
        run_dir.mkdir(parents=True, exist_ok=True)
        payload = {
            "schema": "e2m.error.v1",
            "stage": failure.stage,
            "message": str(failure),
            "stderr": failure.stderr,
        }
        (run_dir / "error.json").write_text(
            json.dumps(payload, ensure_ascii=False, indent=2) + "\n", encoding="utf-8"
        )
        if failure.stderr:
            (run_dir / "failure.stderr.log").write_text(failure.stderr, encoding="utf-8")
    except OSError:
        pass


def _unique_run_dir(root: Path, name: str) -> Path:
    root.mkdir(parents=True, exist_ok=True)
    candidate = root / name
    if not _is_nonempty(candidate):
        return candidate
    stamp = dt.datetime.now().strftime("%Y%m%d-%H%M%S")
    base = safe_filename(f"{name}-{stamp}")
    candidate = root / base
    counter = 2
    while candidate.exists():
        candidate = root / safe_filename(f"{base}-{counter}")
        counter += 1
    return candidate


def _failure_run_dir(root: Path, source: SourceInput) -> Path:
    digest = hashlib.sha256(source.raw.encode("utf-8")).hexdigest()[:12]
    return _unique_run_dir(root, f"failed-{digest}")


def _resolve_knowledge(value: str | None) -> str:
    if value is not None:
        return validate_knowledge(value)
    if not sys.stdin.isatty():
        print("[Knowledge] --knowledge 未提供；非交互运行安全默认 exclude", flush=True)
        return "exclude"
    print("是否将这份资料加入知识库候选池？", flush=True)
    print("[Y] 是：允许后续提炼为 Concept/MOC", flush=True)
    print("[N] 否：仅保存为英语学习 Source", flush=True)
    print("[C] 取消", flush=True)
    while True:
        answer = sys.stdin.readline()
        if not answer:
            print("[Knowledge] 输入结束；安全默认 exclude", flush=True)
            return "exclude"
        answer = answer.strip().lower()
        if answer in {"y", "yes", "include"}:
            return "include"
        if answer in {"n", "no", "exclude"}:
            return "exclude"
        if answer in {"c", "cancel", "q"}:
            raise KnowledgeCancelled("用户取消当前任务")
        print("请输入 Y、N 或 C：", flush=True)


def _audio_contract_matches(ffprobe: str, audio: Path, output_dir: Path) -> bool:
    if not audio.is_file():
        return False
    try:
        result = run_logged_command(
            [
                ffprobe,
                "-v",
                "error",
                "-show_entries",
                "stream=codec_name,sample_rate,channels",
                "-of",
                "json",
                str(audio),
            ],
            output_dir=output_dir,
            log_prefix="audio-cache-probe",
            stage="Audio",
        )
        payload = json.loads(result.stdout)
        streams = payload.get("streams", [])
        if not isinstance(streams, list) or len(streams) != 1:
            return False
        stream = streams[0]
        return (
            stream.get("codec_name") == "pcm_s16le"
            and str(stream.get("sample_rate")) == "16000"
            and int(stream.get("channels")) == 1
        )
    except (PipelineFailure, OSError, TypeError, ValueError, json.JSONDecodeError):
        return False


def _transcript_cache_matches(
    run_dir: Path,
    source: SourceInput,
    metadata: dict[str, Any],
    *,
    model: str,
    language: str,
    ffprobe: str,
) -> bool:
    try:
        if not source_cache_matches(metadata, source):
            return False
        if not _media_cache_matches(run_dir, metadata):
            return False
        transcript = json.loads((run_dir / "transcript.json").read_text(encoding="utf-8"))
        if not isinstance(transcript, dict):
            return False
        if transcript.get("schema") != TRANSCRIPT_SCHEMA:
            return False
        if transcript.get("source_kind") != source.kind:
            return False
        if transcript.get("model") != model or transcript.get("language") != language:
            return False
        if transcript.get("source_id") != metadata.get("source_id"):
            return False
        expected_fingerprint = metadata.get("local_file_fingerprint") or metadata.get(
            "media_fingerprint"
        )
        if transcript.get("source_fingerprint") != expected_fingerprint:
            return False
        segments = transcript.get("segments")
        if not isinstance(segments, list) or not segments:
            return False
        for segment in segments:
            if not isinstance(segment, dict):
                return False
            if not all(key in segment for key in ("start", "end", "text")):
                return False
        return _audio_contract_matches(ffprobe, run_dir / "audio-16khz-mono.wav", run_dir)
    except (OSError, ValueError, TypeError, json.JSONDecodeError):
        return False


def _transcript_digest(transcript: dict[str, Any]) -> str:
    segments = transcript.get("segments")
    if not isinstance(segments, list):
        raise ValueError("transcript segments contract 无效")
    canonical = json.dumps(
        segments,
        ensure_ascii=False,
        sort_keys=True,
        separators=(",", ":"),
    )
    return hashlib.sha256(canonical.encode("utf-8")).hexdigest()


def _load_cached_selector(
    run_dir: Path,
    source: SourceInput,
    metadata: dict[str, Any],
    transcript: dict[str, Any],
    *,
    duration: float,
    model: str,
    language: str,
) -> tuple[list[dict[str, Any]], dict[str, Any]] | None:
    """Load selector output only when its narrow contract matches this run."""

    try:
        if not source_cache_matches(metadata, source):
            return None
        selector_meta = json.loads((run_dir / "selector.json").read_text(encoding="utf-8"))
        if not isinstance(selector_meta, dict):
            return None
        if selector_meta.get("schema") != SELECTOR_SCHEMA:
            return None
        if selector_meta.get("points_schema") != POINTS_SCHEMA:
            return None
        if selector_meta.get("source_kind") != source.kind:
            return None
        if selector_meta.get("source_id") != metadata.get("source_id"):
            return None
        if selector_meta.get("model") != model or selector_meta.get("language") != language:
            return None
        if selector_meta.get("transcript_sha256") != _transcript_digest(transcript):
            return None
        points = normalize_points(
            json.loads((run_dir / "visual-points.json").read_text(encoding="utf-8")),
            duration,
        )
        if selector_meta.get("points_count") != len(points):
            return None
        return points, selector_meta
    except (OSError, ValueError, TypeError, json.JSONDecodeError):
        return None


def _load_cached_article(
    run_dir: Path,
    source: SourceInput,
    metadata: dict[str, Any],
    transcript: dict[str, Any],
    *,
    model: str,
    language: str,
) -> tuple[Path, str] | None:
    """Load an article body only when its source and transcript digest match."""

    try:
        if not source_cache_matches(metadata, source):
            return None
        article_meta = metadata.get("article")
        if not isinstance(article_meta, dict):
            return None
        if article_meta.get("schema") != ARTICLE_SCHEMA:
            return None
        if article_meta.get("source_kind") != source.kind:
            return None
        if article_meta.get("source_id") != metadata.get("source_id"):
            return None
        if article_meta.get("model") != model or article_meta.get("language") != language:
            return None
        if article_meta.get("transcript_sha256") != _transcript_digest(transcript):
            return None
        article_path = run_dir / "article.md"
        text = article_path.read_text(encoding="utf-8")
        if not text.startswith("---\n"):
            return None
        body = strip_frontmatter(text)
        if not body.strip():
            return None
        expected_hash = article_meta.get("body_sha256")
        if not isinstance(expected_hash, str):
            return None
        if hashlib.sha256(body.encode("utf-8")).hexdigest() != expected_hash:
            return None
        return article_path, body
    except (OSError, ValueError, TypeError, json.JSONDecodeError):
        return None


def _load_cached_url(root: Path, source: SourceInput) -> tuple[Path, dict[str, Any]] | None:
    if not root.is_dir():
        return None
    for candidate in sorted(root.iterdir()):
        if not candidate.is_dir() or candidate.name.startswith("."):
            continue
        try:
            metadata = load_metadata(candidate / "metadata.json")
        except SourceError:
            continue
        if source_cache_matches(metadata, source):
            return candidate, metadata
    return None


def _prepare_local_source(
    source: SourceInput,
    *,
    requested: Path | None,
    force: bool,
    knowledge: str,
    ffprobe: str,
) -> tuple[Path, dict[str, Any], Path, dict[str, Any]]:
    assert source.local_path is not None
    run_dir = build_output_dir(source.local_path, requested)
    existing: dict[str, Any] | None = None
    if _is_nonempty(run_dir):
        if not force:
            raise PipelineFailure("Source Metadata", f"输出目录非空：{run_dir}；换一个目录或加 --force")
        try:
            existing = load_metadata(run_dir / "metadata.json")
        except SourceError as exc:
            raise PipelineFailure("Source Metadata", str(exc), run_dir=run_dir) from exc
        if not source_cache_matches(existing, source):
            raise PipelineFailure(
                "Source Metadata",
                "已有 run 不满足本地文件 fingerprint/source contract，拒绝静默复用",
                run_dir=run_dir,
            )
    run_dir.mkdir(parents=True, exist_ok=True)
    try:
        media_probe = probe_media(ffprobe, source.local_path, run_dir)
    except AcquisitionError as exc:
        raise PipelineFailure(exc.stage, str(exc), run_dir=run_dir, stderr=exc.stderr) from exc
    metadata = build_source_metadata(
        source,
        knowledge=knowledge,
        local_media_file=source.local_path,
        media_probe=media_probe,
    )
    if existing is not None:
        metadata["created"] = existing.get("created", metadata["created"])
        if isinstance(existing.get("article"), dict):
            metadata["article"] = existing["article"]
    write_metadata(run_dir / "metadata.json", metadata)
    return run_dir, metadata, source.local_path, media_probe


def _media_path_from_metadata(run_dir: Path, metadata: dict[str, Any]) -> Path | None:
    value = metadata.get("local_media_file")
    if not isinstance(value, str) or not value:
        return None
    path = Path(value).expanduser()
    if not path.is_absolute():
        path = run_dir / path
    return path.resolve()


def _media_cache_matches(run_dir: Path, metadata: dict[str, Any]) -> bool:
    """Require the cached media identity recorded in the source contract."""

    media = _media_path_from_metadata(run_dir, metadata)
    stored_fingerprint = metadata.get("media_fingerprint")
    if media is None or not media.is_file() or not isinstance(stored_fingerprint, dict):
        return False
    try:
        return stored_fingerprint == file_fingerprint(media)
    except SourceError:
        return False


def _prepare_url_source(
    source: SourceInput,
    *,
    requested: Path | None,
    output_root: Path,
    force: bool,
    knowledge: str,
    ytdlp: str,
    ffprobe: str,
) -> tuple[Path, dict[str, Any], Path, dict[str, Any]]:
    assert source.url is not None
    root = output_root.expanduser().resolve()
    root.mkdir(parents=True, exist_ok=True)
    run_dir: Path | None = requested.expanduser().resolve() if requested else None
    existing: dict[str, Any] | None = None
    staging = False

    if run_dir is None and force:
        cached = _load_cached_url(root, source)
        if cached is not None:
            run_dir, existing = cached
    if run_dir is not None and _is_nonempty(run_dir):
        if not force:
            raise PipelineFailure("Source Metadata", f"输出目录非空：{run_dir}；换一个目录或加 --force")
        if existing is None:
            try:
                existing = load_metadata(run_dir / "metadata.json")
            except SourceError as exc:
                raise PipelineFailure("Source Metadata", str(exc), run_dir=run_dir) from exc
        if not source_cache_matches(existing, source):
            raise PipelineFailure(
                "Source Metadata",
                "已有 run 不满足 URL/source contract，拒绝静默复用",
                run_dir=run_dir,
            )
    if run_dir is None:
        stamp = dt.datetime.now().strftime("%Y%m%d-%H%M%S")
        run_dir = root / f".e2m-staging-{hashlib.sha256(source.raw.encode()).hexdigest()[:12]}-{stamp}"
        run_dir.mkdir(parents=True, exist_ok=False)
        staging = True
    else:
        run_dir.mkdir(parents=True, exist_ok=True)

    try:
        raw_metadata = fetch_metadata(source.url, run_dir, ytdlp=ytdlp)
    except AcquisitionError as exc:
        failure = PipelineFailure(exc.stage, str(exc), run_dir=run_dir, stderr=exc.stderr)
        if staging:
            failed = _failure_run_dir(root, source)
            try:
                shutil.move(str(run_dir), str(failed))
            except OSError:
                failed = run_dir
            failure.run_dir = failed
        _record_failure(failure.run_dir, failure)
        raise failure from exc

    metadata = build_source_metadata(source, knowledge=knowledge, yt_dlp_metadata=raw_metadata)
    if existing is not None:
        if not source_cache_matches(
            existing,
            source,
            expected_url=metadata.get("source_url"),
            expected_source_id=metadata.get("source_id"),
        ):
            failure = PipelineFailure(
                "Source Metadata",
                "yt-dlp 返回的 URL/source ID 与已有 run 不匹配，拒绝复用",
                run_dir=run_dir,
            )
            _record_failure(run_dir, failure)
            raise failure
        for key in ("local_media_file", "media_fingerprint", "media", "article"):
            if key in existing:
                metadata[key] = existing[key]
        metadata["created"] = existing.get("created", metadata["created"])

    if staging:
        final_dir = root / source_run_name(metadata)
        if _is_nonempty(final_dir):
            if force:
                failure = PipelineFailure(
                    "Source Metadata",
                    f"已有同名 run 但未通过 cache 校验：{final_dir}",
                    run_dir=run_dir,
                )
                _record_failure(run_dir, failure)
                raise failure
            final_dir = _unique_run_dir(root, source_run_name(metadata))
        write_metadata(run_dir / "metadata.json", metadata)
        shutil.move(str(run_dir), str(final_dir))
        run_dir = final_dir
    else:
        write_metadata(run_dir / "metadata.json", metadata)

    media = _media_path_from_metadata(run_dir, metadata)
    media_probe: dict[str, Any] | None = None
    if media is not None and media.is_file():
        stored_fingerprint = existing.get("media_fingerprint") if existing else None
        try:
            media_matches = (
                isinstance(stored_fingerprint, dict)
                and stored_fingerprint == file_fingerprint(media)
            )
        except SourceError:
            media_matches = False
        if not media_matches:
            media = None
        else:
            try:
                media_probe = probe_media(ffprobe, media, run_dir)
            except AcquisitionError:
                media = None
    if media is None:
        print("[Video Download] 下载包含 video/audio stream 的媒体", flush=True)
        try:
            media, media_probe = download_video(
                source.url,
                run_dir,
                ytdlp=ytdlp,
                ffprobe=ffprobe,
            )
        except AcquisitionError as exc:
            raise PipelineFailure(exc.stage, str(exc), run_dir=run_dir, stderr=exc.stderr) from exc
        metadata = build_source_metadata(
            source,
            knowledge=knowledge,
            yt_dlp_metadata=raw_metadata,
            local_media_file=media,
            media_probe=media_probe,
            created=dt.date.fromisoformat(str(metadata["created"])),
        )
        if existing is not None and isinstance(existing.get("article"), dict):
            metadata["article"] = existing["article"]
        write_metadata(run_dir / "metadata.json", metadata)
    assert media_probe is not None
    return run_dir, metadata, media, media_probe


def parse_args(argv: list[str] | None = None) -> argparse.Namespace:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("source", help="本地视频路径或 http/https 视频 URL")
    parser.add_argument("--output", type=Path, help="指定独立 run 目录")
    parser.add_argument("--output-root", type=Path, help="URL 自动 run 目录根目录；默认项目 runs/")
    parser.add_argument(
        "--knowledge",
        choices=("include", "exclude"),
        help="知识库候选池标记；省略时交互询问，非交互默认为 exclude",
    )
    parser.add_argument(
        "--obsidian-dir",
        type=Path,
        help="Obsidian mirror 目录；优先级高于 E2M_OBSIDIAN_DIR",
    )
    parser.add_argument("--ytdlp", default="yt-dlp", help=argparse.SUPPRESS)
    parser.add_argument(
        "--model",
        default=os.environ.get("E2M_WHISPER_MODEL", DEFAULT_MODEL),
        help=f"MLX Whisper 模型或本地目录（默认：{DEFAULT_MODEL}）",
    )
    parser.add_argument("--language", default="en", help="ASR 语言；默认 en")
    parser.add_argument("--points", type=Path, help="手工提供的既有 visual points JSON")
    parser.add_argument(
        "--selector-model",
        default=os.environ.get("E2M_SELECTOR_MODEL", DEFAULT_SELECTOR_MODEL),
        help=f"MLX-LM selector 模型或本地目录（默认：{DEFAULT_SELECTOR_MODEL}）",
    )
    parser.add_argument("--selector-max-tokens", type=int, default=DEFAULT_SELECTOR_MAX_TOKENS)
    parser.add_argument("--article-max-tokens", type=int, default=DEFAULT_ARTICLE_MAX_TOKENS)
    parser.add_argument("--no-selector", action="store_true", help="只完成音频、ASR 和 prompt")
    parser.add_argument("--asr-only", action="store_true", help="只完成音频和 transcript")
    parser.add_argument("--selector-only", action="store_true", help="只复用 transcript 运行 selector")
    parser.add_argument("--frames-only", action="store_true", help="只复用 transcript 和 points 截帧")
    parser.add_argument("--offsets", default="-2,0,2")
    parser.add_argument("--force", action="store_true", help="按 source/model/schema 校验后复用缓存")
    return parser.parse_args(argv)


def main(argv: list[str] | None = None) -> int:
    args = parse_args(argv)
    if args.selector_only and args.points is not None:
        raise SystemExit("--selector-only 不与 --points 一起使用")
    if args.frames_only and args.points is None:
        raise SystemExit("--frames-only 必须同时提供 --points <points.json>")
    if args.frames_only and (args.selector_only or args.asr_only or args.no_selector):
        raise SystemExit("--frames-only 不能与 --selector-only、--asr-only 或 --no-selector 一起使用")
    if args.selector_only and (args.asr_only or args.no_selector):
        raise SystemExit("--selector-only 不能与 --asr-only 或 --no-selector 一起使用")
    if args.asr_only and args.points is not None:
        raise SystemExit("--asr-only 不与 --points 一起使用")
    if args.no_selector and args.points is not None:
        raise SystemExit("--no-selector 不与 --points 一起使用")
    if args.selector_max_tokens < 1 or args.article_max_tokens < 1:
        raise SystemExit("token 数必须是正整数")
    if (args.selector_only or args.frames_only) and not args.force:
        raise SystemExit("--selector-only 和 --frames-only 都要求 --force")

    try:
        source = parse_source(args.source)
        knowledge = _resolve_knowledge(args.knowledge)
    except KnowledgeCancelled:
        print("已取消；未启动 yt-dlp、ffmpeg、Whisper 或 LLM。", flush=True)
        return 0
    except SourceError as exc:
        raise SystemExit(str(exc)) from exc

    run_dir: Path | None = None
    try:
        try:
            if source.kind == "url":
                binaries = check_prerequisites()
            else:
                binaries = {
                    "ffmpeg": require_acquisition_binary("ffmpeg"),
                    "ffprobe": require_acquisition_binary("ffprobe"),
                }
        except AcquisitionError as exc:
            raise PipelineFailure(exc.stage, str(exc), run_dir=run_dir, stderr=exc.stderr) from exc

        if source.kind == "url":
            if args.ytdlp != "yt-dlp":
                binaries["yt-dlp"] = args.ytdlp
            print(f"[Source Metadata] 读取 yt-dlp metadata：{source.url}", flush=True)
            root = args.output_root.expanduser().resolve() if args.output_root else Path(__file__).resolve().parent / "runs"
            run_dir, metadata, media, media_probe = _prepare_url_source(
                source,
                requested=args.output,
                output_root=root,
                force=args.force,
                knowledge=knowledge,
                ytdlp=binaries["yt-dlp"],
                ffprobe=binaries["ffprobe"],
            )
            print(f"[Source Metadata] {metadata.get('title', 'video')} → {run_dir}", flush=True)
            print("[Video Download] 已确认本地媒体包含 video/audio stream", flush=True)
            ffmpeg = binaries["ffmpeg"]
            ffprobe = binaries["ffprobe"]
        else:
            ffmpeg = binaries["ffmpeg"]
            ffprobe = binaries["ffprobe"]
            print(f"[Source Metadata] 本地文件：{source.local_path}", flush=True)
            run_dir, metadata, media, media_probe = _prepare_local_source(
                source,
                requested=args.output,
                force=args.force,
                knowledge=knowledge,
                ffprobe=ffprobe,
            )
            print("[Video Download] 使用本地媒体；未执行 yt-dlp", flush=True)

        audio = run_dir / "audio-16khz-mono.wav"
        transcript_json_path = run_dir / "transcript.json"
        transcript_text_path = run_dir / "transcript.txt"
        prompt_path = run_dir / "visual_selection_prompt.md"
        duration = float(media_probe["duration_s"])

        transcript: dict[str, Any] | None = None
        elapsed = 0.0
        if args.force and _transcript_cache_matches(
            run_dir,
            source,
            metadata,
            model=args.model,
            language=args.language,
            ffprobe=ffprobe,
        ):
            transcript = json.loads(transcript_json_path.read_text(encoding="utf-8"))
            duration = float(transcript["duration_s"])
            elapsed = float(transcript.get("asr_elapsed_s", 0.0))
            print("[Audio] 复用已验证的 16 kHz mono WAV", flush=True)
            print("[Whisper ASR] 复用已验证的 transcript", flush=True)

        if (args.selector_only or args.frames_only) and transcript is None:
            raise PipelineFailure(
                "Transcript",
                "没有符合 source/model/language/schema/WAV contract 的可复用 transcript",
                run_dir=run_dir,
            )

        if transcript is None:
            print(f"[Audio] 提取 16 kHz mono WAV：{audio}", flush=True)
            extract_audio(ffmpeg, media, audio, run_dir)
            print(f"[Whisper ASR] {args.model} language={args.language}", flush=True)
            try:
                import mlx_whisper
            except ImportError as exc:
                raise PipelineFailure(
                    "Whisper ASR",
                    "当前 Python 环境没有 mlx-whisper。请按 requirements.txt 安装依赖。",
                    run_dir=run_dir,
                ) from exc
            started = time.monotonic()
            try:
                result = mlx_whisper.transcribe(
                    str(audio),
                    path_or_hf_repo=args.model,
                    language=args.language,
                    word_timestamps=True,
                    verbose=False,
                )
            except Exception as exc:
                raise PipelineFailure("Whisper ASR", f"mlx-whisper 推理失败：{exc}", run_dir=run_dir) from exc
            elapsed = time.monotonic() - started
            try:
                segments = normalize_segments(result)
            except ValueError as exc:
                raise PipelineFailure("Transcript", str(exc), run_dir=run_dir) from exc
            if not segments:
                raise PipelineFailure("Transcript", "Whisper 没有返回任何 transcript segment", run_dir=run_dir)
            transcript = {
                "schema": TRANSCRIPT_SCHEMA,
                "source_kind": source.kind,
                "source_url": metadata.get("source_url"),
                "source_id": metadata.get("source_id"),
                "source_fingerprint": metadata.get("local_file_fingerprint") or metadata.get("media_fingerprint"),
                "source_video": str(media),
                "audio_file": str(audio),
                "model": args.model,
                "language": result.get("language", args.language),
                "duration_s": duration,
                "asr_elapsed_s": round(elapsed, 3),
                "segments": segments,
            }
            transcript_json_path.write_text(
                json.dumps(transcript, ensure_ascii=False, indent=2) + "\n", encoding="utf-8"
            )
            write_transcript_text(transcript_text_path, segments)

        assert transcript is not None
        segments = transcript["segments"]
        if not transcript_text_path.is_file():
            write_transcript_text(transcript_text_path, segments)
        print(f"[Transcript] {len(segments)} segments; ASR seconds: {elapsed:.2f}", flush=True)
        write_selection_prompt(prompt_path, media, duration, segments)

        selector_meta: dict[str, Any] | None = None
        manifest: dict[str, Any] | None = None
        article_file: Path | None = None
        selector_runtime = None
        if args.asr_only or args.no_selector:
            write_bundle(run_dir / "analysis_bundle.md", transcript, manifest, metadata=metadata)
            print("[Done] 按调试模式停止：未运行 selector、article 或截帧", flush=True)
            print(f"Run output: {run_dir}", flush=True)
            return 0

        if args.points is not None:
            points = load_points(args.points.expanduser().resolve(), duration)
            print(f"[Visual Selection] 使用 points JSON：{len(points)} 个点", flush=True)
        elif args.force and (
            cached_selector := _load_cached_selector(
                run_dir,
                source,
                metadata,
                transcript,
                duration=duration,
                model=args.selector_model,
                language=args.language,
            )
        ) is not None:
            points, selector_meta = cached_selector
            print(f"[Visual Selection] 复用已验证 selector：{len(points)} 个点", flush=True)
        else:
            try:
                from selector import LocalSelector, SelectorError as SelectorRuntimeError, parse_json_value
            except ImportError as exc:
                raise PipelineFailure("Visual Selection", f"无法导入本地 selector：{exc}", run_dir=run_dir) from exc
            print(f"[Visual Selection] 本地 selector：{args.selector_model}", flush=True)
            selector_started = time.monotonic()
            try:
                selector = LocalSelector(args.selector_model)
            except SelectorRuntimeError as exc:
                raise PipelineFailure("Visual Selection", str(exc), run_dir=run_dir) from exc
            selector_runtime = selector.runtime_session
            points = None
            last_error = "未知错误"
            raw_output = ""
            generate_elapsed = 0.0
            attempts = 0
            prompt_text = prompt_path.read_text(encoding="utf-8")
            for attempt in (1, 2):
                attempts = attempt
                request = prompt_text
                if attempt == 2:
                    request += (
                        "\n\nYour previous response failed validation. Correct it now. "
                        "Return only a JSON array using the exact existing points schema. "
                        f"Validation error: {last_error}\nPrevious response:\n{raw_output[:4000]}\n"
                    )
                try:
                    generation_started = time.monotonic()
                    raw_output = selector.generate(request, args.selector_max_tokens)
                    generate_elapsed += time.monotonic() - generation_started
                    payload = parse_json_value(raw_output)
                    points = normalize_points(payload, duration)
                    break
                except (SelectorRuntimeError, ValueError) as exc:
                    last_error = str(exc)
                    if attempt == 1:
                        print(f"[Visual Selection] 输出校验失败，进行一次重试：{last_error}", flush=True)
                    else:
                        raise PipelineFailure(
                            "Visual Selection",
                            f"selector 两次输出都未通过校验：{last_error}",
                            run_dir=run_dir,
                        ) from exc
            assert points is not None
            selector_elapsed = time.monotonic() - selector_started
            selector_meta = {
                "schema": SELECTOR_SCHEMA,
                "points_schema": POINTS_SCHEMA,
                "model": selector.model_id,
                "runtime": f"mlx-lm {selector.runtime}",
                "load_elapsed_s": round(selector.load_elapsed_s, 3),
                "generate_elapsed_s": round(generate_elapsed, 3),
                "elapsed_s": round(selector_elapsed, 3),
                "attempts": attempts,
                "points_count": len(points),
                "source_kind": source.kind,
                "source_id": metadata.get("source_id"),
                "language": args.language,
                "transcript_sha256": _transcript_digest(transcript),
            }
            print(f"[Visual Selection] {len(points)} points; elapsed: {selector_elapsed:.2f}s", flush=True)
        (run_dir / "visual-points.json").write_text(
            json.dumps(points, ensure_ascii=False, indent=2) + "\n", encoding="utf-8"
        )
        if selector_meta is not None:
            (run_dir / "selector.json").write_text(
                json.dumps(selector_meta, ensure_ascii=False, indent=2) + "\n", encoding="utf-8"
            )

        if args.selector_only:
            write_bundle(run_dir / "analysis_bundle.md", transcript, manifest, selector_meta, metadata=metadata)
            print("[Done] selector-only：未生成 article 或截帧", flush=True)
            print(f"Run output: {run_dir}", flush=True)
            return 0

        if not args.frames_only:
            article_path = run_dir / "article.md"
            cached_article = (
                _load_cached_article(
                    run_dir,
                    source,
                    metadata,
                    transcript,
                    model=args.selector_model,
                    language=args.language,
                )
                if args.force
                else None
            )
            if cached_article is not None:
                article_path, article_body = cached_article
                article_path.write_text(add_frontmatter(article_body, metadata), encoding="utf-8")
                article_file = article_path
                print(f"[Article] 复用已验证 article：{article_path}", flush=True)
            else:
                try:
                    from article_generator import ArticleGenerator, SelectorError as ArticleSelectorError
                except ImportError as exc:
                    raise PipelineFailure("Article", f"无法导入 article generator：{exc}", run_dir=run_dir) from exc
                print(f"[Article] 生成 faithful reading article：{article_path}", flush=True)
                article_started = time.monotonic()
                try:
                    article_generator = ArticleGenerator(args.selector_model, runtime=selector_runtime)
                    article_body = article_generator.write_article(
                        transcript_text_path,
                        article_path,
                        max_tokens=args.article_max_tokens,
                        overwrite=args.force or not article_path.exists(),
                    )
                except (ArticleSelectorError, ValueError) as exc:
                    raise PipelineFailure("Article", f"article 生成失败：{exc}", run_dir=run_dir) from exc
                article_file = article_path
                article_path.write_text(add_frontmatter(article_body, metadata), encoding="utf-8")
                metadata["article"] = {
                    "schema": ARTICLE_SCHEMA,
                    "source_kind": source.kind,
                    "source_id": metadata.get("source_id"),
                    "model": article_generator.model_id,
                    "language": transcript.get("language", args.language),
                    "transcript_sha256": _transcript_digest(transcript),
                    "body_sha256": hashlib.sha256(article_body.encode("utf-8")).hexdigest(),
                }
                write_metadata(run_dir / "metadata.json", metadata)
                print(
                    f"[Article] {len(article_body)} chars; elapsed: {time.monotonic() - article_started:.2f}s",
                    flush=True,
                )

        offsets = parse_offsets(args.offsets)
        print(f"[Frames] 定点截帧：{len(points)} 个点 × {len(offsets)} 张", flush=True)
        try:
            manifest = extract_frames(ffmpeg, media, run_dir, points, offsets, duration)
        except PipelineFailure:
            raise
        if article_file is not None:
            obsidian_target = default_obsidian_dir(args.obsidian_dir)
            try:
                obsidian_path = mirror_article(
                    article_file,
                    video=media,
                    target_dir=obsidian_target,
                    metadata=metadata,
                )
            except (OSError, shutil.Error) as exc:
                metadata["obsidian"] = {"status": "failed", "error": str(exc)}
                print(f"[Obsidian] failed: {exc}", flush=True)
            else:
                metadata["obsidian"] = {"status": "success", "path": str(obsidian_path)}
                print(f"[Obsidian] success: {obsidian_path}", flush=True)
            write_metadata(run_dir / "metadata.json", metadata)
        write_bundle(run_dir / "analysis_bundle.md", transcript, manifest, selector_meta, article_file, metadata=metadata)
        frame_count = sum(len(point["frames"]) for point in manifest["points"])
        print("[Done] Complete", flush=True)
        print(f"Run output: {run_dir}", flush=True)
        print(f"Knowledge: {knowledge}", flush=True)
        print(f"transcript segments: {len(segments)}; visual points: {len(points)}; frames: {frame_count}", flush=True)
        return 0
    except PipelineFailure as exc:
        _record_failure(exc.run_dir or run_dir, exc)
        print(f"[{exc.stage}] {exc}", file=sys.stderr)
        if exc.run_dir or run_dir:
            print(f"run: {exc.run_dir or run_dir}", file=sys.stderr)
        return 1
    except (SourceError, AcquisitionError, OSError, ValueError, json.JSONDecodeError) as exc:
        failure = PipelineFailure("Pipeline", str(exc), run_dir=run_dir)
        _record_failure(run_dir, failure)
        print(f"[Pipeline] {exc}", file=sys.stderr)
        return 1


if __name__ == "__main__":
    raise SystemExit(main())
