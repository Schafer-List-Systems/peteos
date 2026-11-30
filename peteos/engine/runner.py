"""Runner - active loop with message queue, approvals, and the REPL reasoning loop."""

from __future__ import annotations

import asyncio
import inspect
import os
import uuid as _uuid
from typing import TYPE_CHECKING, Any, Callable

from peteos.conversation import Context
from peteos.conversation.session import SessionState

from peteos.sandbox import Sandbox, SandboxBuilder
from peteos.chatbot import ChatBot, ChatBotResponse, ChatBotManager, Message, ContentPart, ContextOverflowError
from .commands import HelpCommand, ModelCommand, ModelsCommand, RunnerCommand

from peteos.utils.activeclass import ActiveClass
from peteos.engine.exec_status import ExecStatus, _merge_exec_status
from peteos.engine.events import MessageEvent, ActivityEvent, ActivityState, ApprovalEvent, ToolExecutionEvent
from peteos.engine.executionenvironment import (
    ExecutionEnvironment,
    ToolApprovalStatus,
    ToolExecutionStatus,
)
from peteos.utils import get_logger, json
from peteos.persona.role import Role
from peteos.chatbot.response_types import StopReason

if TYPE_CHECKING:
    from peteos.engine.channel import Channel
    from peteos.conversation.session import Session
    from peteos.persona.agent import Agent

_logger = get_logger(__name__)


class _Hooks:
    """Hook registry interface for a runner.

    Provides a flat merged view for reading and per-owner storage for writing.
    """

    def __init__(self, runner: "Runner") -> None:
        self._runner = runner

    def get(self, hook_point: str) -> list[Callable]:
        """Return a flat merged list of all owners' hooks for this hook point."""
        owners = self._runner._hook_owners
        order = self._runner._hook_owner_order
        result: list[Callable] = []
        for owner in order:
            owner_dict = owners.get(owner, {})
            result.extend(owner_dict.get(hook_point, []))
        return result

    def __getitem__(self, key: tuple[str, str]) -> list[Callable]:
        """Return the internal hooks list for an owner and hook point.

        Allows in-place mutation via .append(), .remove(), etc.
        """
        owner, hook_point = key
        return self._runner._hook_owners.setdefault(owner, {}).setdefault(hook_point, [])

    def __setitem__(self, key: tuple[str, str], value: list[Callable]) -> None:
        """Replace the entire hook list for an owner and hook point."""
        owner, hook_point = key
        self._runner._hook_owners.setdefault(owner, {})[hook_point] = value
        if owner not in self._runner._hook_owner_order:
            self._runner._hook_owner_order.append(owner)

    def hook_points(self) -> set[str]:
        """Return the set of all distinct hook points across all owners."""
        pts: set[str] = set()
        for owner_dict in self._runner._hook_owners.values():
            pts.update(owner_dict.keys())
        return pts


def _tool_result_anchor(group_id: str) -> str:
    """Derive the result placeholder anchor name for a tool call group."""
    return f"{group_id}:tool_result"


class Runner(ActiveClass):
    """Active event-loop with message queue and the REPL reasoning loop.

    Wraps ActiveClass's base event loop and adds:

    - Message queue for incoming messages (``queue_message``)
    - Channel subscriptions and notification publishing
    - ``SessionState`` key-value store (via ``state`` property)
    - ``step()`` reasoning iteration (chatbot -> active_context -> EE -> status)

    Tool call management, approval workflow, and tool execution are
    owned by the ``ExecutionEnvironment``. The Runner delegates to it.

    The ``run()`` loop body consumes events and calls ``step()`` for
    each reasoning iteration.
    """

    def __init__(self, agent: "Agent", session: Session, chatbot: "ChatBot | None" = None) -> None:
        """Initialize the runner for a specific session.

        Grabs role, tool manager from the agent.
        Selects the chatbot from the ChatBotManager based on role.model.

        Args:
            agent: The Agent owning this session.
            session: The Session this runner controls.
            chatbot: Optional chatbot; if None, selects from manager based on role.model.
        """
        super().__init__()
        self._agent = agent
        self._session: Session = session
        self._session_uuid = session.uuid
        self.uuid = session.uuid
        self._channels: set[Channel] = set()
        self._critical_error: BaseException | None = None
        self._idle: asyncio.Event = asyncio.Event()
        self._activity_state: ActivityState = ActivityState.STOPPED

        self._execution_environment = ExecutionEnvironment(
            tool_manager=agent._tool_manager,
            role=agent.role,
            auto_approve_tools=list(agent.role.auto_approve_tools),
            tool_failure_policy="continue",
        )
        # An explicitly injected chatbot pins the runner: the select_chatbot
        # hook is not consulted and the injection survives for the runner's
        # lifetime. Without one, the chatbot resolves lazily on first send.
        self._chatbot: ChatBot | None = chatbot

        # Slash-command registry - built-ins registered here; upper layers
        # may register additional commands for their channels.
        self._commands: dict[str, RunnerCommand] = {}
        for command in (HelpCommand(), ModelsCommand(), ModelCommand()):
            self.register_command(command)
        self._sandbox: Sandbox | None = None
        self._sandbox_builder: SandboxBuilder | None = None
        self._max_truncation_retries = agent.role.max_truncation_retries
        self._truncation_counter: int = 0
        self._hook_owners: dict[str, dict[str, list[Callable]]] = {}
        self._hook_owner_order: list[str] = []

    # ------------------------------------------------------------------ #
    # Properties
    # ------------------------------------------------------------------ #

    @property
    def agent(self) -> "Agent":
        """Return the owning Agent."""
        return self._agent

    @property
    def session(self) -> "Session":
        """Return the Session this runner controls."""
        return self._session

    @property
    def hooks(self) -> "_Hooks":
        """Return the hooks interface for reading and writing hook dictionaries.

        The interface provides:
        - hooks.get(hook_point) -> flat merged list of all owners, in owner order
        - hooks[owner, hook_point] = [callables] -> set/replace full list for owner
        - hooks[owner, hook_point] -> returns internal list for in-place mutation
        """
        return _Hooks(self)

    @property
    def session_uuid(self) -> "_uuid.UUID":
        """Return the session UUID this runner controls."""
        return self._session_uuid

    @property
    def role(self) -> "Role":
        """Return the role for this runner's session."""
        return self._agent.role

    @property
    def execution_environment(self) -> ExecutionEnvironment:
        """Return the execution environment for this runner's session."""
        return self._execution_environment

    @property
    def state(self) -> SessionState:
        """Access the session's mutable state store."""
        return self._session.state

    @property
    def sandbox(self) -> Sandbox | None:
        """Return the sandbox cached on this runner, or None."""
        return self._sandbox

    @sandbox.setter
    def sandbox(self, value: Sandbox | None) -> None:
        self._sandbox = value

    @property
    def sandbox_builder(self) -> SandboxBuilder | None:
        """Return the sandbox builder cached on this runner, or None."""
        return self._sandbox_builder

    @sandbox_builder.setter
    def sandbox_builder(self, value: SandboxBuilder | None) -> None:
        self._sandbox_builder = value

    # ------------------------------------------------------------------ #
    # Chatbot selection
    # ------------------------------------------------------------------ #

    def _select_chatbot(self) -> ChatBot:
        """Select a ChatBot from the class-level manager based on role.model.

        This is the default strategy, used when no select_chatbot hook is
        registered.
        """
        chatbots = ChatBotManager.list_chatbots(self._agent.role.model)
        if not chatbots:
            raise ValueError(
                f"No ChatBot found matching model pattern '{self._agent.role.model}' "
                f"for role '{self._agent.role.name}'"
            )
        return chatbots[0][1]

    async def _resolve_chatbot(self) -> ChatBot | None:
        """Resolve the chatbot through the select_chatbot hook point.

        The hooks receive the runner and return a ChatBot or None. The first
        hook returning a ChatBot wins. Registered hooks that all return None
        are a hard stop - the hook spoke, and the default strategy is not a
        fallback. Without registered hooks the default strategy applies.
        """
        callbacks = self.hooks.get("select_chatbot")
        if not callbacks:
            return self._select_chatbot()

        for callback in callbacks:
            result = callback(self)
            if asyncio.iscoroutine(result):
                result = await result
            if result is not None:
                return result
        return None

    async def switch_chatbot(self) -> ChatBot:
        """Re-resolve the chatbot through the hook point and switch to it.

        The switch takes effect with the next send cycle; a cycle already
        running keeps its snapshot. When the resolution returns nothing and
        there is no chatbot to keep serving, the switch raises.

        Returns:
            The chatbot the runner is using after the switch.

        Raises:
            RuntimeError: If no chatbot could be resolved or kept.
        """
        chatbot = await self._resolve_chatbot()
        if chatbot is None:
            if self._chatbot is None:
                raise RuntimeError(
                    "No chatbot available - the select_chatbot hook resolved nothing"
                )
            _logger.warning(
                "[runner] switch_chatbot: resolution returned nothing - "
                "keeping the current chatbot"
            )
            return self._chatbot

        if self._chatbot is not chatbot:
            previous = self._chatbot._config.model if self._chatbot else "<none>"
            _logger.info(
                "[runner] switching chatbot %s -> %s", previous, chatbot._config.model
            )
        self._chatbot = chatbot
        return chatbot

    # ------------------------------------------------------------------ #
    # Slash commands
    # ------------------------------------------------------------------ #

    def register_command(self, command: RunnerCommand) -> None:
        """Register a slash command in the runner's command registry.

        Registering a command with an existing name replaces it.

        Args:
            command: The command to register.
        """
        self._commands[command.name] = command

    async def dispatch_command(self, line: str) -> str:
        """Dispatch a slash command line and return the response text.

        The command's result is routed by audience: the output returns to
        the calling channel, a broadcast fans out to every attached channel
        through the runner's notifications, and a message is queued for the
        model to reason about.

        Args:
            line: The full command line, including the leading slash.

        Returns:
            The command's response text for the calling channel.
        """
        parts = line[1:].split(maxsplit=1)
        if not parts or not parts[0]:
            return "Usage: /COMMAND [ARGS]"

        name = parts[0].lower()
        args = parts[1].split() if len(parts) > 1 else []

        command = self._commands.get(name)
        if command is None:
            available = ", ".join(f"/{cmd}" for cmd in sorted(self._commands))
            return f"Unknown command: /{name}. Available: {available}"

        result = await command.execute(self, args)

        # Route the result by audience - output returns to the calling
        # channel, a broadcast fans out to every attached channel, and a
        # message is queued for the model to reason about.
        if result.broadcast is not None:
            notice = Message.create(
                "assistant", [ContentPart.create_text(result.broadcast)]
            )
            await self.publish_notification(notice)
        if result.message is not None:
            self.push_event(result.message)
        return result.output or ""

    # ------------------------------------------------------------------ #
    # Context
    # ------------------------------------------------------------------ #

    @classmethod
    def getContext(cls) -> dict | None:
        """Read the live Context from the call stack if Runner.run() is active.

        Returns None if no Runner.run() frame is on the stack (i.e., the caller
        is not running within a Runner).
        """
        # Compute the contract frame signature from the live method so it stays
        # accurate across installations - not a hardcoded string.
        frame_sig = (cls.run.__code__.co_filename, "run")

        # Walk the call stack backwards, looking for the contract frame.
        for frame_info in inspect.stack():
            frame = frame_info.frame
            if (
                frame.f_code.co_filename == frame_sig[0]
                and frame.f_code.co_name == frame_sig[1]
            ):
                # Contract frame found - return the live Context binding.
                ctx = frame.f_locals.get("Context")
                if ctx is not None:
                    return ctx

        # No contract frame on the stack - not called from within Runner.run().
        return None

    @classmethod
    def returns_to_context(cls) -> bool:
        """Return True when the caller's return value flows directly into the agent context.

        Walks the call stack from the caller up to the Runner.run() frame. The
        return reaches the context only when every frame in between belongs to
        the peteos tool-execution machinery. A user-code frame in between -- a
        nested tool call, sandbox code, a hook -- receives the value instead.

        Returns False when no Runner.run() frame is on the stack -- the caller
        was invoked programmatically outside any runner.
        """
        # Compute the contract frame signature from the live method so it stays
        # accurate across installations - not a hardcoded string.
        frame_sig = (cls.run.__code__.co_filename, "run")

        # Derive the machinery boundary from the live module file -- two levels
        # above engine/runner.py is the peteos package root.
        pkg_dir = os.path.dirname(os.path.dirname(cls.run.__code__.co_filename))

        # Walk the call stack from the innermost frame outward.
        stack = inspect.stack()
        for idx, frame_info in enumerate(stack):
            frame = frame_info.frame
            if (
                frame.f_code.co_filename == frame_sig[0]
                and frame.f_code.co_name == frame_sig[1]
            ):
                # Contract frame found -- classify the frames between the caller
                # and run(). stack[0] is this method, stack[1] is the caller.
                for between in stack[2:idx]:
                    # A user-code frame between caller and run receives the value.
                    if not between.frame.f_code.co_filename.startswith(pkg_dir):
                        return False
                return True

        # No contract frame on the stack - not called from within Runner.run().
        return False

    # ------------------------------------------------------------------ #
    # Message queue
    # ------------------------------------------------------------------ #

    async def queue_message(self, message: Message) -> None:
        """Queue a message for processing.

        Non-blocking. Pushes to event_queue and starts the event loop if not running.
        The Runner.run() loop processes the message and runs the
        execution environment.

        Args:
            message: The message to queue.
        """
        if not self.is_running():
            await self.start()
        self._idle.clear()
        self.push_event(message)

    async def wait_for_idle(self, timeout: float | None = None) -> bool:
        """Wait until the runner becomes idle.

        Returns True if the runner became idle, False if the timeout expired.
        """
        try:
            await asyncio.wait_for(self._idle.wait(), timeout=timeout)
            return True
        except asyncio.TimeoutError:
            return False

    def set_critical_error(self, e: BaseException) -> None:
        """Set a critical error to be raised on the next check.

        Called by tools (e.g. produce_output) that detect unrecoverable
        failures during their execution.
        """
        self._critical_error = e

    def take_critical_error(self) -> None:
        """Take and raise a critical error set during step() execution.

        Raises the exception and clears the flag atomically.
        No-op if no error was set.
        """
        err = self._critical_error
        self._critical_error = None
        if err is not None:
            raise err

    # ------------------------------------------------------------------ #
    # Channel subscriptions & notifications
    # ------------------------------------------------------------------ #

    def subscribe(self, channel: "Channel") -> bool:
        """Subscribe a channel to notifications for this runner.

        Returns False if the channel is already subscribed.
        """
        if channel in self._channels:
            return False
        self._channels.add(channel)
        return True

    def unsubscribe(self, channel: "Channel") -> bool:
        """Unsubscribe a channel from notifications for this runner.

        Returns False if the channel is not subscribed.
        """
        if channel not in self._channels:
            return False
        self._channels.remove(channel)
        return True

    async def append_and_notify(
        self, message: Message, floating_anchor: str | None = None,
    ) -> None:
        """
        Append a message to active context and publish a notification.

        If floating_anchor is provided, the anchor is removed first if it
        exists, the message is appended at the messages anchor, and the
        floating anchor is registered at the position where the message
        landed - independent of any floating messages after the anchor.
        """
        # Fire before_message_append hooks with a completely untouched session.
        # Callbacks can inspect session, context, and message - and optionally
        # fork or compact the active context before any state is touched.
        await self._call_before_message_append(self._session, message)

        # Read the active context after hooks have had a chance to fork or replace it.
        context = self._session.active_context

        # We remove any pre-existing floating anchor before appending.
        if floating_anchor is not None:
            context.remove_anchor(floating_anchor)

        # We capture the current end-of-messages position before the insert,
        # then append at the messages anchor - the message lands at messages_idx.
        messages_idx = context.get_anchor_msg_index("messages")

        # Append the message to the context at the messages anchor.
        context.append(message, anchor_point="messages")

        # We register the floating anchor at the position where the message landed.
        # Using the captured pre-append index keeps it stable even when
        # floating messages exist after the messages anchor.
        if floating_anchor is not None:
            context.add_anchor(floating_anchor, messages_idx, after_existing=False)

        # Save the context to disk.
        if self._session._autosave:
            self._session.save()

        # Call hooks and notify channels.
        await self._call_after_message_append(message)
        await self.publish_notification(message)

    async def publish_notification(self, message: Message) -> None:
        """Publish a notification to all subscribed channels."""
        from peteos.engine.events import MessageEvent
        await self._call_before_notification_publish(message)
        await self._notify_channels(MessageEvent(message))

    async def _notify_channels(self, event: MessageEvent | ActivityEvent | ApprovalEvent | ToolExecutionEvent) -> None:
        """Publish a domain event to all subscribed channels."""
        for channel in self._channels:
            await channel._notify(event)

    async def _set_activity(self, state: ActivityState) -> None:
        """Update activity state and notify channels if it changed."""
        if self._activity_state == state:
            return
        self._activity_state = state
        await self._notify_channels(ActivityEvent(state=state))

    # ------------------------------------------------------------------ #
    # Hook callbacks
    # ------------------------------------------------------------------ #

    async def call_hooks(self, hook_point: str, *args: Any) -> Any | None:
        """Call all hooks for hook_point from the runner's hooks, merging ExecStatus results."""
        # Get the flat merged list of all owners' hooks for this hook point, in owner order.
        callbacks = self.hooks.get(hook_point)

        # Accumulate ExecStatus results across all callbacks. None means no status yet.
        merged: ExecStatus | None = None

        for callback in callbacks:
            # Call the hook with the provided arguments. May be sync or async.
            result = callback(*args)

            # Resolve a coroutine result before inspecting it.
            if asyncio.iscoroutine(result):
                result = await result

            # Merge the status if the hook returned one. Non-ExecStatus results are ignored.
            if isinstance(result, ExecStatus):
                merged = _merge_exec_status(merged, result)

        return merged

    async def call_hooks_deny(self, hook_point: str, *args: Any) -> Any | None:
        """Call hooks for hook_point, returning the first deny tuple (False, reason) if any."""
        callbacks = self.hooks.get(hook_point)
        for callback in callbacks:
            result = callback(*args)
            if asyncio.iscoroutine(result):
                result = await result
            if isinstance(result, tuple) and len(result) == 2 and result[0] is False:
                return result
        return None

    async def _call_before_message_append(self, session: Session, message: Message) -> None:
        """Fire before_message_append hooks."""
        await self.call_hooks("before_message_append", self, session, message)

    async def _call_after_message_append(self, message: Message) -> None:
        """Fire after_message_append hooks."""
        await self.call_hooks("after_message_append", self, message)

    async def _call_before_notification_publish(self, message: Message) -> None:
        """Fire before_notification_publish hooks."""
        await self.call_hooks("before_notification_publish", self, message)

    # ------------------------------------------------------------------ #
    # step() - the core reasoning iteration
    # ------------------------------------------------------------------ #

    async def step(self) -> tuple[ExecStatus, Message | None]:
        """Execute one reasoning iteration: chatbot -> create tool group.

        If a foreground tool call group already exists, returns PENDING
        so the run loop can finish it before calling step() again.

        Otherwise, calls the chatbot, appends the response, and creates
        a foreground tool call group if tool calls are present.

        Returns:
            Tuple of (status, response_message).
        """
        # --- If there's a foreground tool call group, don't call chatbot ---
        foreground = self._execution_environment.get_foreground_group()
        if foreground is not None:
            if not await self._handle_tool_group():
                _logger.debug("[runner] step(): Foreground tool call group exists, skipping chatbot.")
                return (ExecStatus.PENDING, None)

        # --- Phase 1: Call chatbot ---
        response, chatbot = await self._send_to_chatbot()

        # --- Phase 2: Error handling ---
        if "error" in response.data:
            _logger.warning("Chatbot returned error, skipping response: %s", response.data["error"])
            return (ExecStatus.CRITICAL, None)

        # --- Phase 2.5: Handle max_tokens truncation (answer too long) ---
        truncation_result = await self._handle_response_truncation(response, chatbot)
        if truncation_result is not None:
            return truncation_result

        # --- Phase 3: Use the normalized message from the chatbot ---
        response_msg: Message = response.message

        # Normalize tool_use parts: the LLM does not set approval_status, so we
        # ensure it is PENDING before any downstream code reads it.
        for cp in response_msg.content:
            if cp.type == "tool_use" and cp.approval_status is None:
                cp.set_approval_status(ToolApprovalStatus.PENDING)

        # We put the message into the queue and register it as the last assistant message.
        await self.append_and_notify(response_msg, floating_anchor="message_in_process")
        content_parts = response_msg.content
        has_text_part = response.has_text_part

        # --- Phase 4: Create foreground tool call group if tool calls present ---
        if any(cp.type == "tool_use" for cp in content_parts):
            await self._process_assistant_message(self._session.active_context)

        if any(cp.type == "tool_use" for cp in content_parts):
            _logger.debug("[runner] step(): Tool calls present, returning CONTINUE for tool execution.")
            return (ExecStatus.CONTINUE, response_msg)

        if not has_text_part:
            _logger.debug("[runner] step(): Response contained only reasoning part(s).")
            return (ExecStatus.CONTINUE, response_msg)

        if self._agent.role.behavior_policy == "continuous":
            _logger.debug("[runner] step(): Continuous agent produced text, keeping loop active.")
            return (ExecStatus.CONTINUE, response_msg)

        _logger.debug("[runner] step(): Had final answer.")
        return (ExecStatus.FINISHED, response_msg)

    async def _process_assistant_message(self, context: Context) -> bool:
        """
        Set up the EE to handle tool calls from the last message in the context.

        The last message is already in the context. This function bridges the
        in-memory EE state to the already-persisted message: it creates the tool
        call group, registers the calls, and appends the result placeholder.

        Idempotent - if the group for this message already exists (e.g. on restore),
        this is a no-op and returns True.

        Returns True when a group exists (created or pre-existing), False if the
        last message has no tool_use parts or the context is empty.
        """
        # We guard against a missing message_in_process anchor.
        if not any(n == "message_in_process" for n, _ in context.anchor_points):
            return False

        # We retrieve the assistant message and its index from the message_in_process anchor.
        assistant_msg_index = context.get_anchor_msg_index("message_in_process")
        assistant_msg = context.messages[assistant_msg_index]

        # If there are no tool calls present, then there is nothing to set up
        # and we return early.
        content_parts = assistant_msg.content
        if not any(cp.type == "tool_use" for cp in content_parts):
            return False

        # We derive the group identity from the message: the message ID is the
        # group ID, and the result placeholder anchor is derived from it.
        group_id = assistant_msg.id
        tool_result_anchor = _tool_result_anchor(group_id)

        # If the group already exists, then the restore was already applied and
        # we skip silently.
        existing = self._execution_environment.get_foreground_group()
        if existing is not None and existing.id == group_id:
            return True

        # We anchor the result placeholder right after the assistant message,
        # or retrieve the existing one from the context on restore.
        result_message: Message | None = None
        if not context.has_anchor(tool_result_anchor):
            context.add_anchor(tool_result_anchor, assistant_msg_index + 1, after_existing=False)
        else:
            # TODO: I encountered an out-of-bounds bug here:
            #       The tool result message was not written, but the anchor index returned len(messages)
            result_msg_index = context.get_anchor_msg_index(tool_result_anchor)
            if result_msg_index < len(context.messages):
                result_message = context.messages[result_msg_index]

        # We create the foreground group, which registers it in the EE.
        self._execution_environment.create_tool_group(group_id, tool_result_anchor, result_message)

        # On a fresh run we append the empty result message so the LLM sees the slot.
        if result_message is None:
            result_msg = self._execution_environment.get_foreground_group().result_message
            context.append(result_msg, anchor_point=tool_result_anchor)

        # We register each tool_use from the message as a pending record.
        for cp in content_parts:
            if cp.type == "tool_use":
                await self._execution_environment.add_tool_call(cp, runner=self)

        return True

    async def _send_to_chatbot(self) -> tuple[Any, ChatBot]:
        """Materialize context, send to the LLM, and drain the response stream.

        Handles materialization, before_send_to_chatbot, the actual send,
        stream draining, and after_receive_from_chatbot. The caller receives
        the ChatBotResponse for downstream processing only.

        The chatbot resolves lazily on first send and is snapshotted for the
        whole cycle - a concurrent switch cannot split the cycle across two
        chatbots.

        Returns:
            A (ChatBotResponse, ChatBot) tuple - the response and the
            chatbot snapshot that produced it.
        """
        # The chatbot resolves lazily on first send and is snapshotted for
        # the whole cycle - a concurrent switch cannot split the cycle
        # across two chatbots.
        chatbot = self._chatbot
        if chatbot is None:
            chatbot = await self._resolve_chatbot()
            if chatbot is None:
                raise RuntimeError(
                    "No chatbot available - the select_chatbot hook resolved nothing"
                )
            self._chatbot = chatbot

        # Materialize the session context so the chatbot receives a complete view.
        self._session.materialize()
        ctx = self._session.active_context
        tdm = ctx.tool_definitions_message
        tool_count = len(tdm.content) if tdm and tdm.content else 0
        _logger.debug(
            "[runner] _send_to_chatbot(): Materialized context, "
            "tool_definitions_message has %d tools",
            tool_count,
        )

        # Send the context to the LLM and drain the response. On a confirmed
        # context overflow, reduce the context and retry once without hooks.
        try:
            # Notify listeners the context is about to be sent.
            await self.call_hooks("before_send_to_chatbot", self, ctx)

            response = await chatbot.send_context(ctx)
            async for _ in response:
                pass
        except ContextOverflowError:
            # A confirmed context overflow - the context exhaustion handler runs to reduce
            # the context before retrying so the next attempt has a better chance.
            _logger.debug(
                "[runner] _send_to_chatbot: ContextOverflowError - invoking truncation handler",
            )
            if not await self._handle_context_exhaustion(chatbot):
                raise

            # Truncation handler reduced the context. Retry with the updated
            # active_context and no hooks - the overflow is already confirmed.
            _logger.debug(
                "[runner] _send_to_chatbot: Retrying with reduced context (no hooks)",
            )
            await self.call_hooks("before_send_to_chatbot", self, self._session.active_context)
            response = await chatbot.send_context(self._session.active_context)
            async for _ in response:
                pass

        # Stamp each content part with the backend and model of origin.
        # Error responses carry no message - step() handles them as CRITICAL.
        if response.message is not None:
            origin = f"{chatbot._config.name}:{chatbot._config.model}"
            for part in response.message.content:
                part.origin = origin

            # Confirm receipt so listeners can process the response.
            await self.call_hooks("after_receive_from_chatbot", response.message)

        # Debug output
        _logger.debug(
            "[runner] step(): Chatbot response - has_text=%s, content_parts=%d, message_id=%s",
            response.has_text_part,
            len(response.message.content) if response.message else 0,
            response.message.id if response.message else None,
        )
        for i, part in enumerate(response.message.content if response.message else []):
            _logger.debug("[runner] step():   content_part[%d] type=%s", i, part.type)
            if part.type == "text":
                _logger.debug("[runner] step():   content_part[%d] text=%s", i, json.dumps(part.text))
            elif part.type == "tool_use":
                _logger.debug("[runner] step():   content_part[%d] tool_use(name=%s, arguments=%s)", i, part.name, part.arguments)
            elif part.type == "thinking":
                _logger.debug("[runner] step():   content_part[%d] thinking=%s", i, json.dumps(part.text))

        return response, chatbot

    async def _handle_response_truncation(
        self, response: ChatBotResponse, chatbot: ChatBot
    ) -> tuple[ExecStatus, Message] | None:
        """Handle a response that was truncated by max_tokens.

        Drops truncated tool_use parts, appends a system notification
        telling the LLM to be concise, and decides whether to retry or
        error out based on the truncation counter.

        Returns a (status, message) tuple to return from step(), or None
        if the response was not truncated.
        """
        stop_reason = response.data.get("stop_reason")
        if stop_reason != StopReason.MAX_TOKENS:
            if self._truncation_counter > 0:
                _logger.debug("[runner] step(): Non-truncated response, resetting truncation counter.")
                self._truncation_counter = 0
            return None

        self._truncation_counter += 1

        estimated_max_context = (
            self._session.active_context.total_token_count()
            + chatbot._config.max_tokens
        )
        prev = chatbot._config.max_context_limit
        if estimated_max_context < prev:
            chatbot._config.max_context_limit = estimated_max_context
            _logger.debug(
                "[runner] _handle_response_truncation: max_context_limit %d -> %d (tightened from truncation)",
                prev,
                estimated_max_context,
            )
        _logger.warning(
            "[runner] step(): Response truncated (max_tokens). "
            "Truncation #%d of %d.",
            self._truncation_counter,
            self._max_truncation_retries,
        )

        # Truncation can only corrupt the last part.
        # Drop it if it's a tool_use (dangerous) or text (corrupted message).
        # Keep thinking blocks - they represent complete reasoning.
        parts = response.message.content
        content_parts = list(parts)
        truncated_content_part = None
        if content_parts and content_parts[-1].type in ("tool_use", "text"):
            truncated_content_part = content_parts[-1]
            content_parts = content_parts[:-1]
        truncated_msg = Message.create(
            role=response.message.role,
            content_parts=content_parts,
        )
        if truncated_content_part:
            truncated_msg._json_dict['truncated_content_part'] = truncated_content_part.raw_dict
        await self.append_and_notify(truncated_msg)

        # Tell the LLM it was cut off
        truncation_note = (
            f"**[Response truncated by token limit (#{self._truncation_counter}/{self._max_truncation_retries})]**\n"
            "Your previous response was cut off. Please provide a concise final answer."
        )
        note_msg = Message.create(
            role="user",
            content_parts=[ContentPart.create_text(truncation_note)],
        )
        self._session.active_context.append(note_msg)
        await self._call_after_message_append(note_msg)
        await self.publish_notification(note_msg)

        await self.call_hooks(
            "on_truncation",
            self,
            self._truncation_counter,
            self._max_truncation_retries,
        )

        if self._truncation_counter >= self._max_truncation_retries:
            _logger.warning(
                "[runner] step(): Truncation counter exhausted (%d/%d).",
                self._truncation_counter,
                self._max_truncation_retries,
            )
            counter = self._truncation_counter
            self._truncation_counter = 0
            raise RuntimeError(
                f"Truncation exhausted after {counter}/{self._max_truncation_retries} attempts"
            )

        return (ExecStatus.CONTINUE, truncated_msg)

    async def _handle_context_exhaustion(self, chatbot: ChatBot) -> bool:
        """Handle a confirmed context overflow from the LLM backend.

        Tightens the learned upper bound to the context size that just failed,
        then reduces the active_context to fit below the learned lower bound.
        If reduction is possible, the caller retries the send. If not, returns
        False so the original error surfaces.

        Returns:
            True if context was reduced and retry is recommended.
            False if reduction is not possible (cannot shrink enough or no
            learned bounds available yet).
        """
        # Tighten the learned upper bound to the size that just failed.
        cfg = chatbot._config
        failed_size = self._session.active_context.total_token_count() + cfg.max_tokens
        if failed_size < cfg.context_limit_ceil:
            cfg.context_limit_ceil = failed_size
            _logger.debug(
                "[runner] _handle_context_exhaustion: Tightened ceil -> %d",
                failed_size,
            )

        # Strip thinking blocks - they are compressible without losing content.
        reduced = self._session.active_context.strip_thinking()
        reduced_size = reduced.total_token_count()
        _logger.debug(
            "[runner] _handle_context_exhaustion: After strip_thinking: %d tokens (budget=%d)",
            reduced_size,
            cfg.context_limit_floor,
        )

        # If still over budget, apply the rolling token window to finish reduction.
        # Check with some reserve (e.g. due to token counting errors).
        if reduced_size + cfg.max_tokens + 4096 > cfg.context_limit_floor:
            # The cfg.context_limit_floor may still be 0. This is a tricky situation, because we don't know the
            # safe haven. We can only guess. The approach here: take half the ceiling and reduce by max_tokens.
            if cfg.context_limit_floor > 0:
                target_floor = cfg.context_limit_floor
            else:
                target_floor = cfg.context_limit_ceil // 2 - cfg.max_tokens

                # If even that is too small, we take the configured max_tokens, i.e., the allowed answer size.
                if target_floor < 0:
                    target_floor = cfg.max_tokens
            
            reduced = reduced.rolling_token_window((target_floor - cfg.max_tokens)//2)
            reduced_size = reduced.total_token_count()
            _logger.debug(
                "[runner] _handle_context_exhaustion: After rolling_window: %d tokens",
                reduced_size,
            )

        # Update the active context with the reduced version.
        self._session.set_active_context(reduced)
        _logger.debug(
            "[runner] _handle_context_exhaustion: Reduced context to %d tokens (budget=%d)",
            reduced_size,
            cfg.context_limit_floor,
        )
        return True

    # ------------------------------------------------------------------ #
    # Tool group processing - called from run loop
    # ------------------------------------------------------------------ #

    async def _handle_tool_group(self) -> bool:
        """Process all sequential reviewed tool calls.

        Returns True if the foreground group is done and the result message
        was appended to the context. In that case the caller should not
        continue - it should fall through to step().

        Returns False if the group is still pending (waiting for approval).
        In that case the caller should continue.
        """
        # Fetch the foreground group of reviewed and ready-to-execute tool calls.
        foreground = self._execution_environment.get_foreground_group()
        if foreground is None:
            return False

        # Drain all reviewed records and execute each in sequence.
        while foreground.has_reviewed():
            # Pop the next reviewed record from the queue.
            record = foreground.pop_first_reviewed()
            tool_call = record.tool_call
            tool_name = tool_call.name

            # Re-queue if the record is pending async approval resolution.
            if record.tool_call.approval_status == ToolApprovalStatus.PENDING:
                _logger.debug(
                    "[runner] Tool call %s pending, re-inserting for async resolution",
                    tool_name,
                )
                foreground.records.insert(0, record)
                break

            # Skip and halt on denied records - no point retrying.
            if record.tool_call.approval_status == ToolApprovalStatus.DENIED:
                _logger.debug("[runner] Tool call %s denied, skipping execution", tool_name)
                break

            # Notify channels that a tool execution is starting.
            await self._notify_channels(ToolExecutionEvent(tool_result=record.tool_result))

            # Execute the tool and inject its result into the conversation.
            result_str, success = await self._execution_environment.execute_and_inject(record, runner=self)
            if self._session._autosave:
                self._session.save()

            # Notify channels of the result and fire after_tool_execution hooks.
            await self._notify_channels(ToolExecutionEvent(tool_result=record.tool_result))
            await self.call_hooks("after_tool_execution", self, tool_call, result_str, success)

            # Halt on execution failure - deny remaining and stop processing this group.
            if not success:
                foreground.deny_all_remaining(f"Tool '{tool_name}' execution failed")
                _logger.debug("[runner] Tool %s failed", tool_name)
                break

            _logger.debug("Tool %s returned: %s", tool_name, result_str)

        # Group is exhausted - close it, clean up, and return whether a real result was produced.
        if foreground.is_done():
            # We close the foreground group and remove it from the EE.
            self._execution_environment.close_foreground_group()

            # We remove the message_in_process anchor since this group is done.
            self._session.active_context.remove_anchor("message_in_process")

            # We persist the session so the cleaned-up state survives on disk.
            if self._session._autosave:
                self._session.save()

            # We return whether a real result was produced by this group.
            return foreground.any_real_result

        # No reviewed calls remain - log the head of the pending queue for debugging.
        if foreground.records:
            first = foreground.records[0]
            args_preview = first.tool_call.arguments[:200] if first.tool_call.arguments else ""
            _logger.debug(
                "[runner] _handle_tool_group: "
                "approval_status=%s execution_status=%s tool=%s call_id=%s args=%s",
                first.tool_call.approval_status,
                first.tool_result.execution_status,
                first.tool_call.name, first.tool_call.call_id, args_preview,
            )

        # Group still has pending/queued records - step() should continue waiting.
        return False

    # ------------------------------------------------------------------ #
    # Event loop (ActiveClass.run)
    # ------------------------------------------------------------------ #

    async def run(self) -> None:
        """Main reasoning loop.

        Drains the event queue, then calls ``step()`` to get a chatbot
        response and potentially create a foreground tool call group.
        When a foreground group exists, calls ``_handle_tool_group`` for
        each approved tool call.
        """
        # Establish the stack-frame context contract: this binding is read by
        # Runner.getContext() to identify the active session and runner for the
        # current call stack, without any shared mutable state.
        Context = {"session_uuid": self.session_uuid, "runner": self}

        have_new_message = False
        try:
            while self.is_running():
                foreground = self._execution_environment.get_foreground_group()

                # Idle when there is nothing to do
                if not have_new_message and not self.has_event() and (not foreground or not foreground.has_reviewed()):
                    waiting_due_to_pending = foreground is not None and foreground.has_pending()
                    if not waiting_due_to_pending:
                        # Nothing to do - sleeping, can be interrupted by an incoming event.
                        await self._set_activity(ActivityState.SLEEPING)
                        self._idle.set()
                    else:
                        # Blocked on external approval - waiting for the approval event.
                        await self._set_activity(ActivityState.WAITING)
                    if not await self._wait_for_event() or not self.is_running():
                        continue
                    if not waiting_due_to_pending:
                        self._idle.clear()

                # Announce active work - we are running this iteration.
                await self._set_activity(ActivityState.RUNNING)

                # drain event queue
                require_reasoning = have_new_message
                while self.has_event():
                    event = self.event_queue.get_nowait()
                    if event is None:
                        continue

                    if isinstance(event, Message):
                        await self.append_and_notify(event)
                        have_new_message = True
                        require_reasoning = True

                    elif isinstance(event, ApprovalEvent):
                        # Handle the approval event. returns handled == True, if a tool call was handled.
                        #  We can therefore potentially execute a tool.
                        handled, group_id = self._execution_environment._handle_approval(event)
                        if not group_id:
                            continue

                        # Try to execute a tool. If we could execute a tool, we can reason about the result.
                        if await self._handle_tool_group():
                            require_reasoning = True

                if not require_reasoning and (not foreground or not foreground.has_reviewed()):
                    continue

                # Send context to chatbot and get a response, already passing the tool calls
                try:
                    status, response_msg = await self.step()
                    hook_status = await self.call_hooks("after_step", status)
                    hook_return = hook_status if hook_status is not None else status
                    _logger.debug("[runner] after_step hook returned status=%s, final=%s", hook_status, hook_return)
                except Exception as e:
                    _logger.error("[runner] step/hook raised exception: %s: %r", type(e).__name__, e)
                    self._critical_error = e
                    await self._set_activity(ActivityState.SLEEPING)
                    self._idle.set()
                    continue
                finally:
                    have_new_message = False

                if hook_return == ExecStatus.CRITICAL:
                    _logger.debug("[runner] run(): Execution error, exiting loop.")
                    break
                _logger.debug("[runner] run(): Iterating...")

        finally:
            # Announce that the runner has stopped and clean up any dangling tool calls.
            await self._set_activity(ActivityState.STOPPED)
            foreground = self._execution_environment.get_foreground_group()
            if foreground is not None and foreground.has_unfinished():
                _logger.warning(
                    "[runner] Tool calls left unexecuted at stop: %s",
                    [r.tool_call.name for r in foreground.records if r.tool_result.execution_status != ToolExecutionStatus.EXECUTED],
                )
                foreground.deny_all_remaining("Tool call denied because of an interrupt to the runner")

    async def _wait_for_event(self, timeout: float | None = None) -> bool:
        """Block until an event arrives in the queue.

        Fast-path: if an event is already queued, returns True immediately.
        Otherwise waits on asyncio.Event for wake-up signal.

        Uses a retry loop to handle spurious wakeups.
        Returns True if an event is available, False on timeout.
        """
        if not self.event_queue.empty():
            return True

        self._event_trigger.clear()
        loop = asyncio.get_event_loop()
        deadline = (loop.time() + timeout) if timeout else None

        while self.is_running():
            remaining = (deadline - loop.time()) if deadline else None
            try:
                await asyncio.wait_for(
                    self._event_trigger.wait(),
                    timeout=remaining,
                )
            except asyncio.TimeoutError:
                return False

            if not self.event_queue.empty():
                return True

            remaining = (deadline - loop.time()) if deadline else None
            if remaining is not None and remaining <= 0:
                return False
