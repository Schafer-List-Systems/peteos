"""Tests for the _restore_agentic_object restore hook."""

from unittest.mock import patch

from peteos.oap.agentic_object import _persist_oap_json, _restore_agentic_object
from peteos.oap.adaptive_object import AdaptiveObject


class SimpleAdaptiveObject(AdaptiveObject):
    """Minimal adaptive object for restore tests."""

    def noop(self) -> str:
        return ""


class TestRestoreAgenticObject:
    """Tests for thread-level robustness during object restore."""

    async def test_failing_thread_does_not_abort_restore(self):
        """One broken thread is logged and skipped — the remaining threads
        still pre-warm and the restore hook completes."""
        obj = SimpleAdaptiveObject()
        obj._oap_json["name"] = "pete"
        obj._oap_json["thread_store"] = {"broken": "s1", "working": "s2"}
        _persist_oap_json(obj)

        attempts = []

        async def _start_runner(thread_id):
            attempts.append(thread_id)
            if thread_id == "broken":
                raise KeyError("Session s1 not in session_store")

        with patch.object(obj, "start_runner", side_effect=_start_runner):
            await _restore_agentic_object(obj)

        assert attempts == ["broken", "working"]

    async def test_failure_log_names_object_thread_and_session(self, caplog):
        """The error names the object, the thread, and the session — the
        administrator can find exactly what is broken."""
        obj = SimpleAdaptiveObject()
        obj._oap_json["name"] = "pete"
        obj._oap_json["thread_store"] = {"broken": "s1"}
        _persist_oap_json(obj)

        async def _start_runner(thread_id):
            raise KeyError("Session s1 not in session_store")

        with patch.object(obj, "start_runner", side_effect=_start_runner):
            await _restore_agentic_object(obj)

        assert "pete" in caplog.text
        assert "broken" in caplog.text
        assert "s1" in caplog.text
