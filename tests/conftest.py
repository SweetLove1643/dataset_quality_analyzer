"""Shared pytest fixtures and source-tree immutability snapshot helpers."""

from __future__ import annotations

import hashlib
import os
from pathlib import Path

from PIL import Image


def write_png(path: Path, width: int = 100, height: int = 80, color: tuple[int, int, int] = (40, 120, 200)) -> Path:
    """Create a valid RGB PNG image at `path`."""
    path.parent.mkdir(parents=True, exist_ok=True)
    img = Image.new("RGB", (width, height), color=color)
    img.save(path, format="PNG")
    img.close()
    return path


def write_jpeg(path: Path, width: int = 100, height: int = 80, color: tuple[int, int, int] = (180, 90, 60)) -> Path:
    """Create a valid RGB JPEG image at `path`."""
    path.parent.mkdir(parents=True, exist_ok=True)
    img = Image.new("RGB", (width, height), color=color)
    img.save(path, format="JPEG", quality=90)
    img.close()
    return path


def write_text(path: Path, content: str) -> Path:
    """Write UTF-8 text file creating parent directories."""
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(content, encoding="utf-8")
    return path


def snapshot_tree(root: Path) -> dict[str, str]:
    """Capture SHA-256 hashes of every file and list of every directory under `root`."""
    snap: dict[str, str] = {}
    for cur_dir, dirnames, filenames in os.walk(root, followlinks=False):
        cur = Path(cur_dir)
        for d in sorted(dirnames):
            rel = (cur / d).relative_to(root).as_posix()
            snap[f"dir:{rel}"] = "<dir>"
        for f in sorted(filenames):
            fpath = cur / f
            rel = fpath.relative_to(root).as_posix()
            if fpath.is_symlink():
                snap[f"symlink:{rel}"] = str(os.readlink(fpath))
            else:
                h = hashlib.sha256()
                with open(fpath, "rb") as fh:
                    h.update(fh.read())
                snap[f"file:{rel}"] = h.hexdigest()
    return snap
