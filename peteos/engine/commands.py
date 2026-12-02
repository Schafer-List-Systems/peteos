"""Slash-command infrastructure for the runner.

Channels dispatch slash commands through the runner's command registry.
A command's result routes by audience: ``output`` goes to the calling
channel only, ``broadcast`` fans out to every attached channel through
the runner's notifications, and ``message`` is pushed into the runner's
event queue so the model can reason about the result.
"""

from __future__ import annotations

import re
from dataclasses import dataclass
from typing import TYPE_CHECKING, List

from peteos.chatbot.manager import ChatBotManager
from peteos.conversation import ContentPart, Message

if TYPE_CHECKING:
    from .runner import Runner


@dataclass
class CommandResult:
    """The routing decision of an executed command.

    A command may target several audiences at once: ``output`` answers the
    calling channel, ``broadcast`` notifies every attached channel through
    the runner's notifications, and ``message`` is queued for the model to
    reason about.
    """

    output: str | None = None
    broadcast: str | None = None
    message: Message | None = None


class RunnerCommand:
    """Base class for runner slash commands.

    Subclasses declare a unique ``name`` and implement ``execute``. The
    runner's registry dispatches to them; ``help`` documents the command
    for users.
    """

    name: str = ""
    help: str = ""

    async def execute(self, runner: Runner, args: List[str]) -> CommandResult:
        """Execute the command with the parsed arguments."""
        raise NotImplementedError


class ModelsCommand(RunnerCommand):
    """List the available models and the session's priorities."""

    name = "models"
    help = "List the available models and the session's model priorities."

    async def execute(self, runner: Runner, args: List[str]) -> CommandResult:
        """Assemble the offer, the session priorities, and the active model."""
        lines = ["Available models:"]
        for model_id, chatbot in ChatBotManager.list_available():
            lines.append(
                f"  {model_id} (backend: {chatbot._config.name}, "
                f"priority: {chatbot.priority})"
            )

        # The session whitelist is authoritative - show it next to the offer.
        priorities = runner.session.model_priorities
        if priorities:
            lines.append("Session model priorities:")
            for pattern, priority in priorities.items():
                lines.append(f"  {pattern} -> {priority}")

        # The active model, if the runner has resolved one already.
        if runner._chatbot is not None:
            lines.append(f"Active model: {runner._chatbot._config.model}")
        else:
            lines.append("Active model: none (resolved on first send)")

        return CommandResult(output="\n".join(lines))


class HelpCommand(RunnerCommand):
    """List the registered commands with their help text."""

    name = "help"
    help = "List the available commands."

    async def execute(self, runner: Runner, args: List[str]) -> CommandResult:
        """Assemble the command listing from the runner's registry."""
        lines = ["Available commands:"]
        for command in sorted(runner._commands.values(), key=lambda cmd: cmd.name):
            lines.append(f"  /{command.name} - {command.help}")
        return CommandResult(output="\n".join(lines))


class ModelCommand(RunnerCommand):
    """Set a model priority on the session: /model MODEL PRIORITY."""

    name = "model"
    help = "Set a session model priority: /model MODEL PRIORITY"

    async def execute(self, runner: Runner, args: List[str]) -> CommandResult:
        """Record the priority, persist the session, and re-resolve."""
        if len(args) != 2:
            return CommandResult(output="Usage: /model MODEL PRIORITY")
        model, raw_priority = args

        # The priority is an integer - a malformed one aborts the command
        # before anything is mutated.
        try:
            priority = int(raw_priority)
        except ValueError:
            return CommandResult(
                output=f"Invalid priority: {raw_priority!r} - expected an integer"
            )

        # The model is a regular expression - an invalid one would crash
        # every later selection pass, so it is rejected before anything
        # is mutated or persisted.
        try:
            re.compile(model)
        except re.error:
            return CommandResult(
                output=f"Invalid model pattern: {model!r} - not a valid regular expression"
            )

        # The session level overrides lower ladder levels for the models it
        # names - models it does not name keep their lower-level priorities.
        previous = runner._chatbot
        priorities = runner.session.model_priorities or {}
        priorities[model] = priority
        runner.session.model_priorities = priorities

        # Persist the wish - it survives restarts and restores.
        if runner.session._autosave:
            runner.session.save()

        # Re-resolve through the hook point - the ladder reads the updated
        # priorities and the runner switches when the selection changed.
        chatbot = await runner.switch_chatbot()

        # Surface whether the wish is currently fulfillable by the offer.
        output = f"Model priority set: {model} -> {priority}. "
        output += f"Active model: {chatbot._config.model}."
        if not any(re.search(model, model_id) for model_id, _ in ChatBotManager.list_available()):
            output += f" Note: {model!r} is not currently offered by any backend."

        # The notice fans out to every channel only when the model changed -
        # a priority on an already-active model is caller-scoped feedback.
        if previous is not chatbot:
            broadcast = f"Session model switched to {chatbot._config.model}."
            return CommandResult(output=output, broadcast=broadcast)
        return CommandResult(output=output)
