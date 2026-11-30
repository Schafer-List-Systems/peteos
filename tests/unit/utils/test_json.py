"""Tests for the peteos JSON module wrapper - strict-first, tolerant fallback.

The contract: valid strict JSON parses with the stdlib C parser and never
touches the tolerant backend; JSON5 extensions fall back to the tolerant
backend; every string-level parse failure surfaces as json.JSONDecodeError
regardless of which backend raised; dumps/dump are always strict.
"""

import io
import json
from unittest.mock import patch

import json5
import pytest

import peteos.utils.json as peteos_json

# JSON5 extensions the stdlib C parser rejects but the tolerant backend accepts.
JSON5_SAMPLES = [
    ('{"a": 1,}', {"a": 1}),           # trailing comma
    ('{a: 1}', {"a": 1}),              # unquoted key
    ('{"a": 1} // comment', {"a": 1}), # line comment
    ("{'a': 1}", {"a": 1}),            # single quotes
]


class TestLoadsStrictFirst:
    """Tests for the strict backend taking valid JSON."""

    def test_valid_json_uses_strict_backend(self):
        """Valid strict JSON parses without touching the tolerant backend."""
        with patch("peteos.utils.json._json") as mock_tolerant:
            result = peteos_json.loads('{"a": 1}')

        assert result == {"a": 1}
        mock_tolerant.loads.assert_not_called()

    def test_kwargs_pass_through_to_strict(self):
        """Keyword arguments reach the strict parser untouched."""
        result = peteos_json.loads("[1.5]", parse_float=lambda s: f"<{s}>")
        assert result == ["<1.5>"]


class TestLoadsTolerantFallback:
    """Tests for JSON5 extensions falling back to the tolerant backend."""

    @pytest.mark.parametrize("sample, expected", JSON5_SAMPLES)
    def test_tolerant_fallback_parses_json5_extensions(self, sample, expected):
        """Input the strict parser rejects is re-parsed by the tolerant backend."""
        assert peteos_json.loads(sample) == expected

    def test_fallback_backend_is_actually_invoked(self):
        """A strict parse failure really re-parses with the tolerant backend."""
        with patch("peteos.utils.json._json") as mock_tolerant:
            mock_tolerant.loads.side_effect = json5.loads

            with pytest.raises(json.JSONDecodeError):
                peteos_json.loads("{{{")
            mock_tolerant.loads.assert_called_once()


class TestLoadsErrorInterface:
    """Tests for the stable exception interface on string-level failures."""

    @pytest.mark.parametrize("sample", ["{{{", "nope"])
    def test_invalid_string_surfaces_jsondecodererror(self, sample):
        """A tolerant backend ValueError is surfaced as json.JSONDecodeError."""
        with pytest.raises(json.JSONDecodeError):
            peteos_json.loads(sample)

    def test_non_string_int_propagates_typeerror(self):
        """Non-string input is a caller error - the TypeError propagates.

        Both backends raise TypeError for an int, so the fallback chain
        lets it through unchanged.
        """
        with pytest.raises(TypeError):
            peteos_json.loads(123)

    def test_none_surfaces_jsondecodererror_via_fallback(self):
        """None: strict raises TypeError, json5 raises ValueError - the
        wrapper surfaces the latter as json.JSONDecodeError.

        Pins the current backend inconsistency for wrong input types.
        """
        with pytest.raises(json.JSONDecodeError):
            peteos_json.loads(None)


class TestLoad:
    """Tests for the stream-based loader."""

    def test_load_text_stream(self):
        assert peteos_json.load(io.StringIO('{"a": 1}')) == {"a": 1}

    def test_load_byte_stream_decodes(self):
        assert peteos_json.load(io.BytesIO(b'{"a": 1}')) == {"a": 1}

    def test_load_json5_content_falls_back(self):
        """A failed strict parse must not break the tolerant fallback."""
        assert peteos_json.load(io.StringIO("{a: 1}")) == {"a": 1}

    def test_load_reads_stream_exactly_once(self):
        """The stream is read once - the fallback works on the held data."""

        class _CountingStream(io.StringIO):
            read_count = 0

            def read(self, *args):
                self.read_count += 1
                return super().read(*args)

        stream = _CountingStream("{a: 1}")
        result = peteos_json.load(stream)

        assert result == {"a": 1}
        assert stream.read_count == 1


class TestDump:
    """Tests for strict serialization."""

    def test_dumps_matches_strict_json(self):
        obj = {"a": 1, "b": "text", "c": [1, 2]}
        assert peteos_json.dumps(obj) == json.dumps(obj)

    def test_dumps_kwargs_pass_through(self):
        obj = {"a": 1}
        assert peteos_json.dumps(obj, indent=2) == json.dumps(obj, indent=2)

    def test_dump_writes_to_stream(self):
        stream = io.StringIO()
        peteos_json.dump({"a": 1}, stream)
        assert stream.getvalue() == json.dumps({"a": 1})


def test_jsondecodererror_reexport():
    """The module re-exports json.JSONDecodeError as its stable error type."""
    assert peteos_json.JSONDecodeError is json.JSONDecodeError
