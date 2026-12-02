"""Tests for the runner's slash-command registry and dispatch."""

from unittest.mock import AsyncMock, patch

import pytest

from peteos.engine.commands import CommandResult, RunnerCommand
from peteos.engine.runner import Runner
from tests.unit.engine.test_runner import (
    _make_mock_agent,
    _make_mock_chatbot,
    _make_mock_session,
    chatbot_manager_mock,
)


def _runner_with_priorities(chatbot_manager_mock, priorities) -> tuple[Runner, AsyncMock]:
    """Create a runner with a current chatbot and set session priorities.

    Returns the runner and the mocked chatbot it currently holds.
    """
    session = _make_mock_session()
    session.model_priorities = priorities
    agent = _make_mock_agent(session)
    current = _make_mock_chatbot(content=[{"type": "text", "text": "old"}])
    current._config.model = "old-model"
    runner = Runner(agent=agent, session=session, chatbot=current)
    return runner, current


class TestDispatch:
    """Tests for dispatch_command parsing and routing."""

    async def test_unknown_command_lists_available(self, chatbot_manager_mock):
        session = _make_mock_session()
        agent = _make_mock_agent(session)
        runner = Runner(agent=agent, session=session)

        output = await runner.dispatch_command("/foo bar")

        assert "Unknown command: /foo" in output
        assert "/models" in output and "/model" in output

    async def test_bare_slash_returns_usage(self, chatbot_manager_mock):
        session = _make_mock_session()
        agent = _make_mock_agent(session)
        runner = Runner(agent=agent, session=session)

        output = await runner.dispatch_command("/")

        assert "Usage:" in output

    async def test_models_lists_offer_and_priorities(self, chatbot_manager_mock):
        session = _make_mock_session()
        session.model_priorities = {"gpt": 5}
        agent = _make_mock_agent(session)
        runner = Runner(agent=agent, session=session, chatbot=_make_mock_chatbot())

        # The command reads the offer from the real manager class - patch it
        # there, not on the runner-module reference the fixture mocks.
        offer = [("m1", _make_mock_chatbot()), ("m2", _make_mock_chatbot())]
        with patch("peteos.chatbot.manager.ChatBotManager.list_available", return_value=offer):
            output = await runner.dispatch_command("/models")

        assert "Available models:" in output
        assert "m1" in output and "m2" in output
        assert "gpt -> 5" in output
        assert "Active model:" in output

    async def test_model_sets_priority_and_switches(self, chatbot_manager_mock):
        session = _make_mock_session()
        session.model_priorities = {}
        agent = _make_mock_agent(session)
        runner = Runner(agent=agent, session=session, chatbot=_make_mock_chatbot())
        runner.switch_chatbot = AsyncMock(
            return_value=_make_mock_chatbot(content=[{"type": "text", "text": "new"}])
        )

        await runner.dispatch_command("/model new-model 10")

        assert session.model_priorities == {"new-model": 10}
        session.save.assert_called_once()
        runner.switch_chatbot.assert_awaited_once()

    async def test_model_switch_broadcasts_to_all_channels(self, chatbot_manager_mock):
        session = _make_mock_session()
        session.model_priorities = {}
        agent = _make_mock_agent(session)
        current = _make_mock_chatbot()
        current._config.model = "old-model"
        runner = Runner(agent=agent, session=session, chatbot=current)
        switched = _make_mock_chatbot()
        switched._config.model = "new-model"
        runner.switch_chatbot = AsyncMock(return_value=switched)

        with patch("peteos.engine.runner.Runner.publish_notification") as publish:
            await runner.dispatch_command("/model new-model 10")

        publish.assert_awaited_once()
        broadcast = publish.call_args[0][0]
        assert "new-model" in broadcast.printable()

    async def test_model_without_switch_does_not_broadcast(self, chatbot_manager_mock):
        """A priority on the already-active model is caller-scoped feedback."""
        session = _make_mock_session()
        session.model_priorities = {}
        agent = _make_mock_agent(session)
        current = _make_mock_chatbot()
        current._config.model = "old-model"
        runner = Runner(agent=agent, session=session, chatbot=current)
        runner.switch_chatbot = AsyncMock(return_value=current)

        with patch("peteos.engine.runner.Runner.publish_notification") as publish:
            await runner.dispatch_command("/model old-model 10")

        publish.assert_not_awaited()

    async def test_model_invalid_priority_aborts(self, chatbot_manager_mock):
        session = _make_mock_session()
        session.model_priorities = {}
        agent = _make_mock_agent(session)
        runner = Runner(agent=agent, session=session, chatbot=_make_mock_chatbot())

        output = await runner.dispatch_command("/model gpt-4 abc")

        assert "Invalid priority" in output
        assert session.model_priorities == {}

    async def test_model_invalid_pattern_aborts(self, chatbot_manager_mock):
        """An invalid regular expression is rejected before anything is
        mutated - a stored one would crash every later selection pass."""
        session = _make_mock_session()
        session.model_priorities = {}
        agent = _make_mock_agent(session)
        runner = Runner(agent=agent, session=session, chatbot=_make_mock_chatbot())

        output = await runner.dispatch_command("/model gpt-( 10")

        assert "Invalid model pattern" in output
        assert session.model_priorities == {}
        session.save.assert_not_called()

    async def test_model_usage_on_wrong_arg_count(self, chatbot_manager_mock):
        session = _make_mock_session()
        session.model_priorities = {}
        agent = _make_mock_agent(session)
        runner = Runner(agent=agent, session=session, chatbot=_make_mock_chatbot())

        output = await runner.dispatch_command("/model gpt-4")

        assert "Usage: /model MODEL PRIORITY" in output
        assert session.model_priorities == {}


class TestHelpCommand:
    """Tests for the help command listing."""

    async def test_help_lists_registered_commands(self, chatbot_manager_mock):
        session = _make_mock_session()
        agent = _make_mock_agent(session)
        runner = Runner(agent=agent, session=session)

        output = await runner.dispatch_command("/help")

        assert "Available commands:" in output
        assert "/help" in output
        assert "/models" in output
        assert "/model - Set a session model priority: /model MODEL PRIORITY" in output

    async def test_help_includes_custom_registered_commands(self, chatbot_manager_mock):
        """Commands registered by upper layers appear in the listing."""
        session = _make_mock_session()
        agent = _make_mock_agent(session)
        runner = Runner(agent=agent, session=session)

        class CustomCommand(RunnerCommand):
            name = "custom"
            help = "Does something custom."

            async def execute(self, runner, args):
                return CommandResult(output="")

        runner.register_command(CustomCommand())
        output = await runner.dispatch_command("/help")

        assert "/custom - Does something custom." in output
