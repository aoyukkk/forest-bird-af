"""Content keys and atomic cache publication. Metadata commits a matching NPZ last."""
from __future__ import annotations

import hashlib
import json
import os
from contextlib import contextmanager
from pathlib import Path
from tempfile import NamedTemporaryFile

from .geometry import pack_masks_npz


def digest(value):
    # Normalize integer frame indices to JSON keys before ordering.
    normalized = json.loads(json.dumps(value, allow_nan=False))
    payload = json.dumps(normalized, sort_keys=True, ensure_ascii=False, separators=(",", ":"))
    return hashlib.sha256(payload.encode()).hexdigest()


def file_hash(path):
    with path.open("rb") as f:
        return hashlib.file_digest(f, "sha256").hexdigest()


@contextmanager
def atomic_path(path: Path):
    path.parent.mkdir(parents=True, exist_ok=True)
    with NamedTemporaryFile(dir=path.parent, suffix=path.suffix, delete=False) as f:
        tmp = Path(f.name)
    try:
        yield tmp
        os.replace(tmp, path)
    finally:
        tmp.unlink(missing_ok=True)


def write_json(path, data):
    with atomic_path(path) as tmp:
        tmp.write_text(json.dumps(data, ensure_ascii=False, allow_nan=False), encoding="utf-8")


def read_json(path):
    try:
        obj = json.loads(path.read_text(encoding="utf-8"))
        return obj if isinstance(obj, dict) else None
    except (OSError, ValueError):
        return None


def metadata_path(path):
    return path.with_name(path.stem + "_meta.json")


def save_masks(path, masks, key, **extra):
    with atomic_path(path) as tmp:
        pack_masks_npz(tmp, masks)
        checksum = file_hash(tmp)
    meta = {**key, "npz_sha256": checksum, **extra}
    write_json(metadata_path(path), {**meta, "metadata_hash": digest(meta)})
    return meta


def mask_metadata(path, key):
    data = read_json(metadata_path(path))
    if not data or any(data.get(k) != v for k, v in key.items()):
        return None
    try:
        if data.pop("metadata_hash", None) == digest(data) and data.get("npz_sha256") == file_hash(path):
            return data
    except (OSError, ValueError):
        pass
    return None
