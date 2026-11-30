"""Atomic file writes - a crash mid-write never leaves a partial file."""

from __future__ import annotations

import os
import tempfile
from contextlib import suppress
from pathlib import Path


def atomic_write_text(
    path: str | Path, text: str, tmp_path: str | Path | None = None
) -> None:
    """Write text to path atomically.

    The text lands in a temporary file next to the target -- either the one
    provided by the caller via ``tmp_path`` or a unique, exclusively created
    name -- is flushed and fsynced, and is then swapped into place with
    os.replace, a single atomic operation. Any failure removes the temporary
    file and leaves the previous file intact; a hard crash mid-write can
    leave one orphaned temporary behind, which never collides with later
    writes.

    A caller-provided ``tmp_path`` must reside next to the target so the
    swap stays on one filesystem, and it becomes owned by the write: it is
    consumed by the swap or removed on failure.
    """
    target = Path(path)
    target.parent.mkdir(parents=True, exist_ok=True)

    # The temporary file is either caller-provided or uniquely created here.
    if tmp_path is not None:
        tmp = Path(tmp_path)
    else:
        fd, tmp_name = tempfile.mkstemp(
            dir=target.parent, prefix=f"{target.name}.", suffix=".tmp"
        )
        tmp = Path(tmp_name)

    try:
        # A caller-provided tmp is opened by path; a created tmp arrives
        # with its descriptor already open.
        if tmp_path is not None:
            f = open(tmp, "w", encoding="utf-8")
        else:
            f = os.fdopen(fd, "w", encoding="utf-8")

        with f:
            f.write(text)
            f.flush()
            os.fsync(f.fileno())

        os.replace(tmp, target)
    except BaseException:
        # Any failure - including cancellation - removes the temporary file
        # and keeps the previous file serving.
        with suppress(OSError):
            os.unlink(tmp)
        raise
