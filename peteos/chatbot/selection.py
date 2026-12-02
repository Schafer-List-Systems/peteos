"""Chatbot selection — resolve an offer of available models against a
precedence ladder of whitelists.

The resolver is pure mechanism: it knows model ids, patterns and priorities —
never sessions, roles or agentic objects. The caller assembles the ladder
from wherever its configuration lives, highest precedence first, and applies
the policy for a failed resolution.

Each ladder level is one of:

- ``None`` — the level is absent; selection passes through to the next level.
- ``str`` — a bare regex, normalized to a single-entry whitelist.
- ``dict`` — a whitelist mapping regex patterns to priorities.

The ladder merges per model: a model takes its priority from the
highest-precedence level that names it — a higher level overrides lower
levels for the models it names, while models it does not name keep their
lower-level values. A model matching no entry at any level is not viable;
an offer with no viable model is a hard stop — the caller decides what an
unfulfilled whitelist means. When no level is present at all, the offer's
own priorities order the full offer — the global default.
"""

import re

from .chatbot import ChatBot


def _normalize_level(level: dict[str, int] | str | None) -> dict[str, int] | None:
    """Normalize one ladder level to a whitelist dict, or None when absent.

    A bare regex becomes a single-entry whitelist with priority 0 — one
    constraint, no opinion about ordering. Degenerate levels (None, empty
    string, empty dict) are absent: they constrain nothing and must never
    hard-stop the selection.
    """
    if level is None or not level:
        return None
    if isinstance(level, str):
        return {level: 0}
    return dict(level)


def _viable_models(
    offer: list[tuple[str, ChatBot]],
    whitelists: list[dict[str, int]],
) -> list[tuple[int, str, ChatBot]]:
    """Filter the offer to models matching at least one ladder entry.

    The ladder merges per model: a model takes its priority from the
    highest-precedence level containing a matching entry — a higher level
    overrides lower levels for the models it names. Within one level, a
    model matching several entries takes its highest entry priority —
    the strongest wish expressed for it.

    Args:
        offer: The available models as (model_id, chatbot) pairs.
        whitelists: The normalized ladder, highest precedence first.

    Returns:
        The viable models as (entry_priority, model_id, chatbot) triples.
    """
    viable: list[tuple[int, str, ChatBot]] = []
    for model_id, chatbot in offer:
        # Walk the ladder top-down — the first level with a matching entry
        # decides the model's priority; lower levels yield to it even when
        # they would rank the model higher.
        for whitelist in whitelists:
            priorities = [
                priority
                for pattern, priority in whitelist.items()
                if re.search(pattern, model_id)
            ]
            if priorities:
                viable.append((max(priorities), model_id, chatbot))
                break
    return viable


def _best_viable(viable: list[tuple[int, str, ChatBot]]) -> ChatBot:
    """Return the chatbot of the best-ranked viable model.

    The ranking is entry priority first, the chatbot's own priority second,
    and the model id last — deterministic even when everything ties.
    """
    # min() over negated priorities — highest entry priority and highest
    # chatbot priority win, and the ascending model id breaks the rest.
    _, _, chatbot = min(
        viable, key=lambda v: (-v[0], -v[2].priority, v[1])
    )
    return chatbot


def resolve_chatbot(
    offer: list[tuple[str, ChatBot]],
    ladder: list[dict[str, int] | str | None],
) -> ChatBot | None:
    """Resolve the winning chatbot from an offer against a whitelist ladder.

    The ladder merges per model: a model takes its priority from the
    highest-precedence level that names it — a session-level entry
    overrides the same model's object-level value, while models the
    session does not name keep their lower-level values. The merged
    ranking orders the offer: entry priority first, then chatbot
    priority, then model id. A model matching no entry anywhere is not
    viable; an offer with no viable model is a hard stop — the caller
    decides what an unfulfilled whitelist means. With no level present
    at all, the chatbot priorities order the full offer.

    Args:
        offer: The available models — one (model_id, chatbot) pair per
            model the manager currently holds.
        ladder: The selection configurations, highest precedence first.
            Each level is None (absent), a bare regex, or a
            {pattern: priority} whitelist dict.

    Returns:
        The winning ChatBot, or None when the offer is empty or no
        model matches any ladder level.
    """
    # Absent levels drop out — the remaining ladder merges per model.
    whitelists = [
        whitelist
        for whitelist in (_normalize_level(level) for level in ladder)
        if whitelist is not None
    ]

    # Every level contributes: a model is prioritized by the highest level
    # that names it, and models named nowhere are not viable.
    if whitelists:
        viable = _viable_models(offer, whitelists)
        if not viable:
            return None
        return _best_viable(viable)

    # No level present — the chatbot priorities order the full offer.
    viable = [(chatbot.priority, model_id, chatbot) for model_id, chatbot in offer]
    if not viable:
        return None
    return _best_viable(viable)
