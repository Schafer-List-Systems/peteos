"""Tests for the AgenticObject select_chatbot hook - the model priority ladder."""

from unittest.mock import MagicMock, patch

import pytest

from peteos.chatbot.chatbot import ChatBot
from peteos.chatbot.chatbotconfig import ChatBotConfig
from peteos.chatbot.manager import ChatBotManager
from peteos.chatbot.simplemock import SimpleMockChatBot
from peteos.oap.agentic_object import AgenticObject
from peteos.oap.adaptive_object import AdaptiveObject


class SimpleAdaptiveObject(AdaptiveObject):
    """Minimal adaptive object for hook tests."""

    def noop(self) -> str:
        return ""


def _chatbot(model_id: str, priority: int = 0) -> ChatBot:
    """Create a mock chatbot carrying the given model id and priority."""
    chatbot = SimpleMockChatBot([])
    chatbot._config = ChatBotConfig(
        name="test", url="mock://", model=model_id, priority=priority,
    )
    return chatbot


def _mock_runner(session_priorities, role_model=".*"):
    """Create a mock runner exposing session and role for the hook."""
    runner = MagicMock()
    runner.session.model_priorities = session_priorities
    runner.agent.role.model = role_model
    return runner


@pytest.fixture
def offer():
    """Patch the manager's offer with two prioritized mock chatbots."""
    chatbots = {"a": _chatbot("a", 5), "b": _chatbot("b", 9)}
    with patch.object(
        ChatBotManager, "list_available",
        return_value=[(model_id, chatbot) for model_id, chatbot in chatbots.items()],
    ):
        yield chatbots


@pytest.fixture(autouse=True)
def _object():
    """Create the object under test and clean up its instance directory."""
    obj = SimpleAdaptiveObject()
    yield obj


class TestSelectionHook:
    """Tests for AgenticObject._select_chatbot - the model priority ladder."""

    def test_session_level_overrides_class_ranking(self, _object, offer):
        """A session-named model outranks the class '.*' matches."""
        runner = _mock_runner(session_priorities={"b": 1})
        assert _object._select_chatbot(runner) is offer["b"]

    def test_unfulfilled_session_level_falls_through(self, _object, offer):
        """A session wish for an unoffered model does not block - the class
        level's '.*' keeps every model viable and global priorities decide."""
        runner = _mock_runner(session_priorities={"nonexistent": 5})
        _object._oap_json["model_priorities"] = {}
        assert _object._select_chatbot(runner) is offer["b"]

    def test_session_priority_orders_matches(self, _object, offer):
        """Both models viable - the session priorities decide."""
        runner = _mock_runner(session_priorities={"a": 10, "b": 1})
        assert _object._select_chatbot(runner) is offer["a"]

    def test_object_level_applies_when_session_absent(self, _object, offer):
        runner = _mock_runner(session_priorities=None)
        _object._oap_json["model_priorities"] = {"a": 1}
        assert _object._select_chatbot(runner) is offer["a"]

    def test_role_model_applies_when_object_absent(self, _object, offer):
        runner = _mock_runner(session_priorities=None, role_model="b")
        _object._oap_json["model_priorities"] = {}
        assert _object._select_chatbot(runner) is offer["b"]

    def test_role_default_matches_whole_offer(self, _object, offer):
        """The role default '.*' matches everything - global priorities decide."""
        runner = _mock_runner(session_priorities=None, role_model=".*")
        _object._oap_json["model_priorities"] = {}
        # "b" carries the higher registry priority.
        assert _object._select_chatbot(runner) is offer["b"]

    def test_unfulfilled_whitelist_is_a_hard_stop(self, _object, offer):
        """No model matching any level yields None - the caller applies
        the policy for the hard stop."""
        runner = _mock_runner(
            session_priorities={"nonexistent": 5}, role_model="also-nonexistent-.*"
        )
        _object._oap_json["model_priorities"] = {}
        assert _object._select_chatbot(runner) is None

    def test_empty_whitelists_fall_through_to_global(self, _object, offer):
        """Empty whitelists are absent - the global priorities rank the offer."""
        runner = _mock_runner(session_priorities={})
        _object._oap_json["model_priorities"] = {}
        assert _object._select_chatbot(runner) is offer["b"]
