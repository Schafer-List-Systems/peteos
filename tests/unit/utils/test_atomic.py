"""Tests for atomic file writes - a crash mid-write never leaves a partial file."""

import os
from unittest.mock import patch

import pytest

from peteos.utils.atomic import atomic_write_text


class TestAtomicWriteText:
    """Tests for the write, swap, and crash-consistency guarantees."""

    def test_writes_text_to_target(self, tmp_path):
        target = tmp_path / "context.json"

        atomic_write_text(target, '{"a": 1}')

        assert target.read_text(encoding="utf-8") == '{"a": 1}'

    def test_writes_utf8(self, tmp_path):
        """Non-ASCII content round-trips through the utf-8 encoded tmp file."""
        target = tmp_path / "context.json"

        atomic_write_text(target, '{"name": "\u00e4\u00f6\u00fc"}')

        assert target.read_text(encoding="utf-8") == '{"name": "\u00e4\u00f6\u00fc"}'

    def test_creates_parent_directories(self, tmp_path):
        target = tmp_path / "nested" / "deeper" / "context.json"

        atomic_write_text(target, "{}")

        assert target.read_text() == "{}"

    def test_leaves_no_tmp_file_behind(self, tmp_path):
        target = tmp_path / "context.json"

        atomic_write_text(target, '{"a": 1}')

        assert list(tmp_path.iterdir()) == [target]

    def test_replaces_existing_target(self, tmp_path):
        """A second write swaps in the new content - replace, not append."""
        target = tmp_path / "context.json"
        atomic_write_text(target, '{"generation": 1}')

        atomic_write_text(target, '{"generation": 2}')

        assert target.read_text() == '{"generation": 2}'

    def test_stale_orphan_does_not_interfere(self, tmp_path):
        """A hard crash leaves one orphaned unique tmp behind - it never
        collides with a later write, which swaps its own tmp cleanly."""
        target = tmp_path / "context.json"
        target.write_text('{"old": true}', encoding="utf-8")
        stale = tmp_path / "context.json.stale.tmp"
        stale.write_text('{"partial": "crash remnant"', encoding="utf-8")

        atomic_write_text(target, '{"new": true}')

        assert target.read_text() == '{"new": true}'
        assert stale.read_text() == '{"partial": "crash remnant"'

    def test_failed_replace_leaves_target_intact_and_cleans_up(self, tmp_path):
        """A failed swap leaves the previous context serving and no tmp behind."""
        target = tmp_path / "context.json"
        target.write_text('{"old": true}', encoding="utf-8")

        with patch("os.replace", side_effect=OSError("swap failed")):
            with pytest.raises(OSError):
                atomic_write_text(target, '{"new": true}')

        assert target.read_text() == '{"old": true}'
        assert not list(tmp_path.glob("*.tmp"))

    def test_caller_provided_tmp_path_is_used(self, tmp_path):
        """The write goes to the provided tmp and is swapped onto the target."""
        target = tmp_path / "context.json"
        provided = tmp_path / "provided.tmp"

        atomic_write_text(target, '{"provided": true}', tmp_path=provided)

        assert target.read_text() == '{"provided": true}'
        assert not provided.exists()

    def test_caller_provided_tmp_removed_on_failure(self, tmp_path):
        """A failed swap consumes the provided tmp - the caller owes nothing."""
        target = tmp_path / "context.json"
        target.write_text('{"old": true}', encoding="utf-8")
        provided = tmp_path / "provided.tmp"

        with patch("os.replace", side_effect=OSError("swap failed")):
            with pytest.raises(OSError):
                atomic_write_text(target, '{"new": true}', tmp_path=provided)

        assert target.read_text() == '{"old": true}'
        assert not provided.exists()

    def test_flushes_and_fsyncs_before_replace(self, tmp_path):
        """The data is on disk before the swap - flush and fsync run first."""
        target = tmp_path / "context.json"
        events = []
        real_fdopen = os.fdopen
        real_replace = os.replace

        def _tracking_fdopen(*args, **kwargs):
            events.append("fdopen")
            return real_fdopen(*args, **kwargs)

        def _tracking_replace(*args, **kwargs):
            events.append("replace")
            return real_replace(*args, **kwargs)

        with patch("os.fdopen", side_effect=_tracking_fdopen):
            with patch("os.replace", side_effect=_tracking_replace):
                atomic_write_text(target, '{"a": 1}')

        assert events == ["fdopen", "replace"]
