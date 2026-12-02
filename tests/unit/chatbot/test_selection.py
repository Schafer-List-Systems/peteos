"""Tests for the chatbot selection resolver."""

from peteos.chatbot.chatbot import ChatBot
from peteos.chatbot.chatbotconfig import ChatBotConfig
from peteos.chatbot.selection import resolve_chatbot
from peteos.chatbot.simplemock import SimpleMockChatBot


def _chatbot(model_id: str, priority: int = 0) -> ChatBot:
    """Create a mock chatbot carrying the given model id and priority."""
    chatbot = SimpleMockChatBot([])
    chatbot._config = ChatBotConfig(
        name="test", url="mock://", model=model_id, priority=priority,
    )
    return chatbot


class TestLadderSemantics:
    """Tests for absence, the per-model merge and the hard stop."""

    def test_absent_levels_pass_through(self):
        """Absent levels never constrain - the global ranking decides."""
        offer = [("m1", _chatbot("m1", 5)), ("m2", _chatbot("m2", 3))]
        assert resolve_chatbot(offer, [None, None]) is offer[0][1]

    def test_higher_level_overrides_its_named_models(self):
        """A model named at several levels takes the highest level's priority."""
        offer = [("gpt", _chatbot("gpt")), ("claude", _chatbot("claude"))]
        ladder = [{"claude": 10}, {"claude": 1, "gpt": 5}]
        # claude takes the session's 10 - the object-level 1 yields; gpt
        # keeps its object-level 5. The session's claude outranks gpt.
        assert resolve_chatbot(offer, ladder) is offer[1][1]

    def test_lower_level_keeps_unnamed_models(self):
        """Models a higher level does not name keep their lower-level values."""
        offer = [("gpt", _chatbot("gpt")), ("claude", _chatbot("claude"))]
        ladder = [{"claude": 1}, {"gpt": 10}]
        # claude gets the session's 1; gpt keeps the object-level 10 and
        # outranks claude - the session did not name gpt.
        assert resolve_chatbot(offer, ladder) is offer[0][1]

    def test_hard_stop_only_when_nothing_matches_anywhere(self):
        """No model matching any level - nothing is viable."""
        offer = [("gpt", _chatbot("gpt"))]
        assert resolve_chatbot(offer, [{"nonexistent": 5}, "gpt-.*"]) is None

    def test_empty_dict_and_empty_string_are_absent(self):
        """Degenerate levels constrain nothing and never hard-stop."""
        offer = [("gpt", _chatbot("gpt", 7)), ("claude", _chatbot("claude", 3))]
        assert resolve_chatbot(offer, [{}, "", None]) is offer[0][1]


class TestRanking:
    """Tests for the priority ordering within one level."""

    def test_entry_priority_ranks_matches(self):
        """The entry with the highest priority ranks its matches first."""
        offer = [("gpt-4o", _chatbot("gpt-4o")), ("gpt-3", _chatbot("gpt-3"))]
        ladder = [{"gpt-4": 10, "gpt": 5}]
        # gpt-4o matches both entries and takes the stronger one (10);
        # gpt-3 only matches "gpt" (5). Last-match-wins would break this.
        assert resolve_chatbot(offer, ladder) is offer[0][1]

    def test_chatbot_priority_breaks_entry_ties(self):
        """Equal entry priorities - the chatbot's own priority decides."""
        offer = [("a", _chatbot("a", 5)), ("b", _chatbot("b", 9))]
        ladder = [{"a": 3, "b": 3}]
        assert resolve_chatbot(offer, ladder) is offer[1][1]

    def test_model_id_breaks_full_ties(self):
        """Equal priorities on everything - the model id decides, ascending."""
        offer = [("b", _chatbot("b")), ("a", _chatbot("a"))]
        assert resolve_chatbot(offer, [None]) is offer[1][1]


class TestOfferEdges:
    """Tests for degenerate offers and matching semantics."""

    def test_empty_offer_returns_none(self):
        """No models available - nothing can be resolved."""
        assert resolve_chatbot([], [None, ".*"]) is None

    def test_search_matches_substrings(self):
        """Patterns match anywhere in the model id - search, not fullmatch."""
        offer = [("gpt-4o", _chatbot("gpt-4o"))]
        assert resolve_chatbot(offer, ["gpt-4"]) is offer[0][1]

    def test_no_levels_at_all_ranks_globally(self):
        """An empty ladder is the global default - priorities over the offer."""
        offer = [("m1", _chatbot("m1")), ("m2", _chatbot("m2", 3))]
        assert resolve_chatbot(offer, []) is offer[1][1]
