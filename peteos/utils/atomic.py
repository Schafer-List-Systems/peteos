"""Atomic file writes - a crash mid-write never leaves a partial file."""

from __future__ import annotations

import os
import tempfile
from contextlib import suppress
from pathlib import Path


def atomic_write_text(path: str | Path, text: str) -> None:
    """Write text to path atomically.

    The text lands in a true temporary file next to the target - a unique,
    exclusively created name, so concurrent writers never share a tmp path -
    is flushed and fsynced, and is then swapped into place with os.replace,
    a single atomic operation. Any failure removes the temporary file and
    leaves the previous file intact; a hard crash mid-write can leave one
    orphaned temporary behind, which never collides with later writes.
    """
    target = Path(path)
    target.parent.mkdir(parents=True, exist_ok=True)

    fd, tmp_name = tempfile.mkstemp(
        dir=target.parent, prefix=f"{target.name}.", suffix=".tmp"
    )
    try:
        with os.fdopen(fd, "w", encoding="utf-8") as f:
            f.write(text)
            f.flush()
            os.fsync(f.fileno())

        os.replace(tmp_name, target)
    except BaseException:
        # Any failure - including cancellation - removes the temporary file
        # and keeps the previous file serving.
        with suppress(OSError):
            os.unlink(tmp_name)
        raise
