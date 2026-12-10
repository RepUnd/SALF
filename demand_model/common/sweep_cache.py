"""Shared provenance and incremental-cache helpers for manual sweeps."""

from __future__ import annotations

import hashlib
import json
import os
from pathlib import Path
from typing import Any, Iterable, Mapping


SCHEMA_VERSION = 1


def file_sha256(path: str | Path) -> str:
    return hashlib.sha256(Path(path).read_bytes()).hexdigest()


def implementation_fingerprint(
    root: str | Path,
    files: Iterable[str | Path],
) -> dict[str, str]:
    base = Path(root).resolve()
    result: dict[str, str] = {}
    for value in files:
        path = Path(value).resolve()
        try:
            name = str(path.relative_to(base))
        except ValueError:
            name = str(path)
        result[name] = file_sha256(path)
    return dict(sorted(result.items()))


def stable_key(payload: Mapping[str, Any], *, length: int = 16) -> str:
    if length <= 0:
        raise ValueError("key length must be positive")
    encoded = json.dumps(
        payload,
        sort_keys=True,
        separators=(",", ":"),
        ensure_ascii=True,
    ).encode("utf-8")
    return hashlib.sha256(encoded).hexdigest()[:length]


def load_json(path: str | Path) -> dict[str, Any]:
    with Path(path).open(encoding="utf-8") as stream:
        value = json.load(stream)
    if not isinstance(value, dict):
        raise ValueError(f"expected a JSON object: {path}")
    return value


def write_json_atomic(path: str | Path, payload: Mapping[str, Any]) -> None:
    target = Path(path)
    target.parent.mkdir(parents=True, exist_ok=True)
    temporary = target.with_name(f".{target.name}.attempt.{os.getpid()}")
    temporary.write_text(
        json.dumps(payload, indent=2, ensure_ascii=False) + "\n",
        encoding="utf-8",
    )
    temporary.replace(target)


def manifest_matches(
    path: str | Path,
    expected: Mapping[str, Any],
    *,
    required_paths: Iterable[str | Path] = (),
) -> bool:
    try:
        payload = load_json(path)
    except (OSError, ValueError, json.JSONDecodeError):
        return False
    if any(payload.get(key) != value for key, value in expected.items()):
        return False
    if not all(Path(item).is_file() for item in required_paths):
        return False
    checksums = payload.get("artifact_sha256", {})
    if not isinstance(checksums, dict):
        return False
    base = Path(path).parent
    for relative, expected_digest in checksums.items():
        artifact = base / str(relative)
        if not artifact.is_file() or file_sha256(artifact) != expected_digest:
            return False
    return True


__all__ = [
    "SCHEMA_VERSION",
    "file_sha256",
    "implementation_fingerprint",
    "load_json",
    "manifest_matches",
    "stable_key",
    "write_json_atomic",
]
