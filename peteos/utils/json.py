"""JSON module selection with a fast strict parser and tolerant fallback.

Parse order: stdlib json (C parser) → json5 → jsonc.

Strict JSON — everything peteos writes — parses with the stdlib C parser.
The json5/jsonc backends are only a fallback for files that use JSON5
extensions such as comments or unquoted keys (e.g. hand-written
configuration files). The ValueError of the tolerant backends is surfaced
as json.JSONDecodeError — keeping the exception interface stable
regardless of which backend parsed the file.
"""

import json as _strict

# Tolerant backend for JSON5 extensions — selected once at import.
try:
    import json5 as _json  # type: ignore[import-untyped]
except ImportError:
    try:
        import jsonc as _json
    except ImportError:
        _json = _strict

JSONDecodeError = _strict.JSONDecodeError


def loads(s: str, **kwargs) -> object:
    # Strict JSON takes the stdlib C parser — orders of magnitude faster than
    # the pure-Python json5 grammar. Only JSON5 extensions take the slow path.
    try:
        return _strict.loads(s, **kwargs)
    except (ValueError, TypeError):
        pass

    # The tolerant backend re-parses the input and surfaces its ValueError
    # as json.JSONDecodeError — the exception interface stays stable.
    try:
        return _json.loads(s, **kwargs)
    except ValueError as e:
        raise JSONDecodeError(str(e), "", 0) from e


def load(fp, **kwargs) -> object:
    # Read the stream once — a failed strict parse must not leave the file
    # pointer at EOF for the tolerant fallback.
    data = fp.read()

    # Decode bytes to str so both parser backends see the same input type.
    if isinstance(data, bytes):
        data = data.decode("utf-8")
    return loads(data, **kwargs)


def dumps(obj, **kwargs) -> str:
    return _strict.dumps(obj, **kwargs)


def dump(obj, fp, **kwargs) -> None:
    _strict.dump(obj, fp, **kwargs)
