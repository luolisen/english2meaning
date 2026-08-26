#!/usr/bin/env python3
"""Shared source, cache and Source frontmatter contracts for E2M."""

from __future__ import annotations

import datetime as dt
import json
import math
import os
import re
from dataclasses import dataclass
from pathlib import Path
from typing import Any
from urllib.parse import urlsplit, urlunsplit


SOURCE_METADATA_SCHEMA = "e2m.metadata.v1"
TRANSCRIPT_SCHEMA = "e2m.transcript.v1"
SELECTOR_SCHEMA = "e2m.selector.v1"
POINTS_SCHEMA = "e2m.visual-points.v1"
ARTICLE_SCHEMA = "e2m.article.v1"
KNOWLEDGE_VALUES = ("include", "exclude")
DEFAULT_OBSIDIAN_DIR = Path.home() / "Obsidian" / "Sources" / "E2M"
RUN_NAME_LIMIT = 120


class SourceError(ValueError):
    """A source input or source metadata contract error."""


class KnowledgeCancelled(RuntimeError):
    """The user cancelled before any processing subprocess was started."""


@dataclass(frozen=True)
class SourceInput:
    kind: str
    raw: str
    local_path: Path | None = None
    url: str | None = None


def is_http_url(value: str) -> bool:
    """Return true only for a syntactically usable http/https URL."""

    try:
        parsed = urlsplit(value)
    except ValueError:
        return False
    return parsed.scheme.lower() in {"http", "https"} and bool(parsed.netloc)


def normalize_url(value: str) -> str:
    if not is_http_url(value):
        raise SourceError("只接受 http/https URL")
    parsed = urlsplit(value)
    return urlunsplit(
        (
            parsed.scheme.lower(),
            parsed.netloc,
            parsed.path or "/",
            parsed.query,
            "",
        )
    )


def parse_source(value: str | Path) -> SourceInput:
    raw = str(value).strip()
    if not raw:
        raise SourceError("输入 source 不能为空")
    if is_http_url(raw):
        return SourceInput(kind="url", raw=raw, url=normalize_url(raw))

    candidate = Path(raw).expanduser().resolve()
    if not candidate.is_file():
        raise SourceError(f"找不到输入视频文件：{candidate}")
    return SourceInput(kind="local_file", raw=raw, local_path=candidate)


def validate_knowledge(value: str) -> str:
    if value not in KNOWLEDGE_VALUES:
        raise SourceError("--knowledge 只能是 include 或 exclude")
    return value


def file_fingerprint(path: Path) -> dict[str, int]:
    """Use cheap, stable local-file identity without hashing large videos."""

    try:
        stat = path.stat()
    except OSError as exc:
        raise SourceError(f"无法读取本地文件 fingerprint：{path}: {exc}") from exc
    return {"size": int(stat.st_size), "mtime_ns": int(stat.st_mtime_ns)}


def safe_filename(value: str, *, fallback: str = "video", limit: int = RUN_NAME_LIMIT) -> str:
    cleaned = re.sub(r"[\x00-\x1f\\/:*?\"<>|]", "_", str(value))
    cleaned = re.sub(r"\s+", " ", cleaned).strip(" .")
    cleaned = cleaned or fallback
    return cleaned[:limit].rstrip(" .") or fallback


def scalar(metadata: dict[str, Any], *keys: str) -> str | None:
    for key in keys:
        value = metadata.get(key)
        if isinstance(value, (str, int, float)) and not isinstance(value, bool):
            text = str(value).strip()
            if text:
                return text
    return None


def metadata_scalar(metadata: dict[str, Any], *keys: str) -> str | None:
    nested = metadata.get("yt_dlp")
    if isinstance(nested, dict):
        value = scalar(nested, *keys)
        if value is not None:
            return value
    return scalar(metadata, *keys)


def metadata_url(metadata: dict[str, Any], fallback: str | None = None) -> str | None:
    for value in (
        metadata_scalar(metadata, "webpage_url", "original_url"),
        fallback,
    ):
        if value and is_http_url(value):
            return normalize_url(value)
    return None


def metadata_title(metadata: dict[str, Any], fallback: str = "video") -> str:
    return metadata_scalar(metadata, "title") or metadata_scalar(metadata, "id") or fallback


def metadata_id(metadata: dict[str, Any]) -> str | None:
    return metadata_scalar(metadata, "id")


def metadata_author(metadata: dict[str, Any]) -> str | None:
    return metadata_scalar(metadata, "uploader", "channel", "creator")


def metadata_published(metadata: dict[str, Any]) -> str | None:
    upload_date = metadata_scalar(metadata, "upload_date")
    if upload_date and re.fullmatch(r"\d{8}", upload_date):
        try:
            return dt.datetime.strptime(upload_date, "%Y%m%d").date().isoformat()
        except ValueError:
            pass
    timestamp = metadata.get("timestamp")
    if timestamp is None and isinstance(metadata.get("yt_dlp"), dict):
        timestamp = metadata["yt_dlp"].get("timestamp")
    if isinstance(timestamp, (int, float)) and not isinstance(timestamp, bool):
        try:
            if math.isfinite(float(timestamp)):
                return dt.datetime.fromtimestamp(float(timestamp), tz=dt.timezone.utc).date().isoformat()
        except (OverflowError, OSError, ValueError):
            pass
    return None


def metadata_platform(metadata: dict[str, Any]) -> str | None:
    extractor = metadata_scalar(metadata, "extractor_key", "extractor")
    if not extractor:
        return None
    platform = extractor.split(":", 1)[0].split("/", 1)[0].strip().lower()
    return platform or None


def build_source_metadata(
    source: SourceInput,
    *,
    knowledge: str,
    yt_dlp_metadata: dict[str, Any] | None = None,
    local_media_file: Path | None = None,
    media_probe: dict[str, Any] | None = None,
    created: dt.date | None = None,
) -> dict[str, Any]:
    validate_knowledge(knowledge)
    raw_metadata = yt_dlp_metadata or {}
    if source.kind == "url":
        title = metadata_title(raw_metadata, fallback="video")
        source_url = metadata_url(raw_metadata, source.url)
        payload: dict[str, Any] = {
            "schema": SOURCE_METADATA_SCHEMA,
            "source_kind": "url",
            "source_input": source.raw,
            "source_url": source_url,
            "source_id": metadata_id(raw_metadata),
            "title": title,
            "author": metadata_author(raw_metadata),
            "upload_date": metadata_published(raw_metadata),
            "extractor": metadata_scalar(raw_metadata, "extractor_key", "extractor"),
            "knowledge": knowledge,
        }
        if raw_metadata:
            payload["yt_dlp"] = raw_metadata
    else:
        if source.local_path is None:
            raise SourceError("local_file source 缺少 local_path")
        payload = {
            "schema": SOURCE_METADATA_SCHEMA,
            "source_kind": "local_file",
            "source_input": source.raw,
            "title": source.local_path.stem,
            "local_file": str(source.local_path),
            "local_file_fingerprint": file_fingerprint(source.local_path),
            "knowledge": knowledge,
        }

    if local_media_file is not None:
        payload["local_media_file"] = str(local_media_file)
        if local_media_file.is_file():
            payload["media_fingerprint"] = file_fingerprint(local_media_file)
    if media_probe is not None:
        payload["media"] = media_probe
    payload["created"] = (created or dt.date.today()).isoformat()
    return {key: value for key, value in payload.items() if value is not None}


def write_metadata(path: Path, metadata: dict[str, Any]) -> None:
    path.write_text(json.dumps(metadata, ensure_ascii=False, indent=2) + "\n", encoding="utf-8")


def load_metadata(path: Path) -> dict[str, Any]:
    try:
        payload = json.loads(path.read_text(encoding="utf-8"))
    except (OSError, json.JSONDecodeError) as exc:
        raise SourceError(f"无法读取 metadata.json：{path}: {exc}") from exc
    if not isinstance(payload, dict) or payload.get("schema") != SOURCE_METADATA_SCHEMA:
        raise SourceError("metadata.json schema 不匹配 E2M source contract")
    if payload.get("source_kind") not in {"local_file", "url"}:
        raise SourceError("metadata.json 缺少有效 source_kind")
    validate_knowledge(payload.get("knowledge", ""))
    return payload


def source_cache_matches(
    metadata: dict[str, Any],
    source: SourceInput,
    *,
    expected_url: str | None = None,
    expected_source_id: str | None = None,
) -> bool:
    try:
        if metadata.get("source_kind") != source.kind:
            return False
        if source.kind == "url":
            current_url = normalize_url(source.url or source.raw)
            stored_inputs = {
                str(metadata.get("source_input", "")),
                str(metadata.get("source_url", "")),
            }
            url_matches = current_url in stored_inputs or source.raw in stored_inputs
            if expected_url:
                url_matches = url_matches and normalize_url(expected_url) in stored_inputs
            if not url_matches:
                return False
            if expected_source_id is not None and metadata.get("source_id") != expected_source_id:
                return False
            return True
        if source.local_path is None:
            return False
        return metadata.get("local_file_fingerprint") == file_fingerprint(source.local_path)
    except (SourceError, TypeError, ValueError):
        return False


def _yaml_string(value: str) -> str:
    return json.dumps(str(value), ensure_ascii=False)


def build_frontmatter(metadata: dict[str, Any]) -> str:
    """Build deterministic, allowlisted YAML; never include internal paths."""

    knowledge = validate_knowledge(str(metadata.get("knowledge", "")))
    title = str(metadata.get("title") or "video")
    lines = [
        "---",
        f"title: {_yaml_string(title)}",
        "type: source",
        "collection: E2M",
        "source_type: video",
    ]
    if safe_filename(title) != title:
        lines.append(f"source_title: {_yaml_string(title)}")
    platform = metadata_platform(metadata)
    source_url = metadata_url(metadata, metadata.get("source_url"))
    source_id = metadata_id(metadata)
    author = metadata_author(metadata)
    published = metadata_published(metadata)
    if platform:
        lines.append(f"platform: {_yaml_string(platform)}")
    if source_url:
        lines.append(f"source: {_yaml_string(source_url)}")
    if source_id:
        lines.append(f"source_id: {_yaml_string(source_id)}")
    if author:
        lines.extend(["author:", f"  - {_yaml_string(author)}"])
    if published:
        lines.append(f"published: {published}")
    created = str(metadata.get("created") or dt.date.today().isoformat())
    lines.extend(
        [
            f"created: {created}",
            "language: en",
            f"knowledge: {knowledge}",
            "status: raw",
            "topics: []",
            "tags:",
            "  - source",
            "  - source/e2m",
            "---",
        ]
    )
    return "\n".join(lines) + "\n"


def add_frontmatter(body: str, metadata: dict[str, Any]) -> str:
    cleaned = body.lstrip("\ufeff")
    return build_frontmatter(metadata) + cleaned


def strip_frontmatter(text: str) -> str:
    if not text.startswith("---\n"):
        return text
    end = text.find("\n---\n", 4)
    if end < 0:
        return text
    return text[end + len("\n---\n") :]


def source_run_name(metadata: dict[str, Any]) -> str:
    title = safe_filename(str(metadata.get("title") or "video"))
    source_id = safe_filename(str(metadata.get("source_id") or "source"), fallback="source")
    return safe_filename(f"{title}-{source_id}")


def default_obsidian_dir(explicit: Path | None = None) -> Path:
    if explicit is not None:
        return explicit.expanduser().resolve()
    configured = os.environ.get("E2M_OBSIDIAN_DIR")
    return Path(configured).expanduser().resolve() if configured else DEFAULT_OBSIDIAN_DIR
