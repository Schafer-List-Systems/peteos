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

A present level is authoritative: it constrains the offer to models matching
at least one of its patterns and orders them by priority. An empty viable set
is a hard stop — the caller decides what an unfulfilled whitelist means.
When no level is present, the offer's own priorities order the full offer —
the global default.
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
    whitelist: dict[str, int],
) -> list[tuple[int, str, ChatBot]]:
    """Filter the offer to models matching at least one whitelist entry.

    A model matching several entries takes its highest entry priority —
    the strongest wish expressed for it.

    Args:
        offer: The available models as (model_id, chatbot) pairs.
        whitelist: The regex patterns and their priorities.

    Returns:
        The viable models as (entry_priority, model_id, chatbot) triples.
    """
    viable: list[tuple[int, str, ChatBot]] = []
    for model_id, chatbot in offer:
        # Collect the priorities of every entry the model satisfies.
        priorities = [
            priority
            for pattern, priority in whitelist.items()
            if re.search(pattern, model_id)
        ]
        # Models without a matching entry are not viable for this level.
        if priorities:
            viable.append((max(priorities), model_id, chatbot))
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

    The ladder is walked top-down; the first present level is authoritative.
    It constrains the offer to viable models and ranks them by entry
    priority, then chatbot priority, then model id. An empty viable set is
    a hard stop — lower levels are never consulted. With no present level
    at all, the chatbot priorities order the full offer.

    Args:
        offer: The available models — one (model_id, chatbot) pair per
            model the manager currently holds.
        ladder: The selection configurations, highest precedence first.
            Each level is None (absent), a bare regex, or a
            {pattern: priority} whitelist dict.

    Returns:
        The winning ChatBot, or None when the offer is empty or an
        authoritative whitelist matches nothing.
    """
    # Absent levels drop out — the first present one is authoritative.
    whitelists = [_normalize_level(level) for level in ladder]

    for whitelist in whitelists:
        if whitelist is None:
            continue

        # A present level is authoritative: an empty viable set is a hard
        # stop — lower levels are never consulted.
        viable = _viable_models(offer, whitelist)
        if not viable:
            return None
        return _best_viable(viable)

    # No whitelist anywhere — the chatbot priorities order the full offer.
    viable = [(chatbot.priority, model_id, chatbot) for model_id, chatbot in offer]
    if not viable:
        return None
    return _best_viable(viable)
