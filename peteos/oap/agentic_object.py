"""AgenticObject - base class for all OAP objects."""

from __future__ import annotations

import asyncio
import concurrent.futures
import inspect
import os
import time
import types
import uuid
from dataclasses import dataclass, is_dataclass
from pathlib import Path
from typing import Any, Callable

from peteos.chatbot.chatbot import ChatBot
from peteos.chatbot.manager import ChatBotManager
from peteos.chatbot.selection import resolve_chatbot
from peteos.config import ConfigManager
from peteos.conversation import ContentPart, Message
from peteos.conversation.context import Context
from peteos.conversation.session import Session
from peteos.engine import Channel, ExecStatus, Runner
from peteos.oap.agentic_registry import AgenticObjectRegistry
from peteos.oap.decorators import tool
from peteos.oap.error import Error
from peteos.oap import prompts
from peteos.persona.agent import Agent
from peteos.persona.role import Role
from peteos.persona.toolmanager import Tool, ToolManager
from peteos.sandbox import SandboxBuilder
from peteos.utils import atomic_write_text, get_logger, json
from peteos.utils._schema import format_schema_for_prompt, get_schema_description, relaxed_parse_data


_logger = get_logger(__name__)

_AGENT_BASE_DIR = os.environ.get("PETEOS_AGENT_BASE_DIR", "/tmp/peteos")


def _class_info(cls) -> dict[str, str]:
    """Return the class identity for persistence: module path and qualified name.

    Prefers __spec__.module (Python 3.12+, handles dynamic classes), falls back to
    __module__, and finally falls back to no module with only __qualname__.
    """
    spec = getattr(cls, "__spec__", None)
    if spec and (mod := spec.module):
        return {"module": mod, "qualname": cls.__qualname__}
    if (mod := getattr(cls, "__module__", None)):
        return {"module": mod, "qualname": cls.__qualname__}
    return {"module": None, "qualname": cls.__qualname__}


def _persist_oap_json(obj: "AgenticObject") -> None:
    """Persist the OAP state dictionary to disk (thread_store, auto_approve_tools).

    Writes the dictionary to instance_dir/agentic_object.json. Idempotent -
    overwrites the file on every significant state change.
    """
    if not obj._oap_json["persistent"]:
        return
    json_path = obj.instance_dir / "agentic_object.json"
    json_path.parent.mkdir(parents=True, exist_ok=True)
    atomic_write_text(json_path, json.dumps(obj._oap_json, indent=2))


async def _restore_agentic_object(obj: "AgenticObject") -> None:
    """Core restore hook: rehydrates _oap_json, sessions, and runners from disk.

    Loads agentic_object.json and updates _oap_json, then loads each
    Session from {SESSIONS_DIR}/<uuid>/session.json, sets it inactive
    (no mid-call stack to resume), and stores it in _oap_session_store.
    Runner store is left empty - runners are created fresh on invoke_agent, then pre-warmed on restore.
    """
    from peteos.conversation import Session

    # Guard: nothing to restore if the instance has never been persisted
    json_path = obj.instance_dir / "agentic_object.json"
    if not json_path.exists():
        return

    # Restore the OAP state dictionary from disk - thread_store is included
    with open(json_path) as f:
        loaded = json.load(f)
    obj._oap_json.update(loaded)

    # Iterate each restored thread, load its session, deactivate it, and
    # register it in the session store so invoke_agent can route to it
    for persistent_id, session_uuid in obj._oap_json["thread_store"].items():
        # Attempt to load the session from its on-disk location
        try:
            session = Session.load(session_uuid)
        # Session not on disk - log and skip this thread
        except FileNotFoundError:
            _logger.warning(
                "AgenticObject[%s]: session %s not found, skipping thread %s",
                obj._oap_json["name"],
                session_uuid,
                persistent_id,
            )
            continue

        # Deactivate - no mid-call stack to resume on restart
        session.is_active = False

        # We restore the persona hooks so the session is fully functional again.
        obj._oap_agent.restore_session_hooks(session)

        obj._oap_session_store[session_uuid] = session
        _logger.debug(
            "AgenticObject[%s]: restored session %s for thread %s",
            obj._oap_json["name"],
            session_uuid,
            persistent_id,
        )

    # Pre-warm a runner for each restored persistent thread so the object is
    # immediately usable after restore. A thread that cannot be restored is
    # logged with object, thread, and session — one broken thread must not
    # abort the restore chain for the whole object.
    for persistent_id, session_uuid in obj._oap_json["thread_store"].items():
        try:
            await obj.start_runner(persistent_id)
        except Exception as e:
            _logger.error(
                "AgenticObject[%s]: failed to restore thread %s "
                "(session %s): %s",
                obj._oap_json["name"],
                persistent_id,
                session_uuid,
                e,
            )


def _find_outer_binding(name: str, policy_func: Callable) -> Any:
    """Resolve one freevar name from policy_func's enclosing scope to its live value.

    Used at dispatch time when a freevar is not in the tool-call arguments
    (e.g. 'self' or a local constant). Walks the policy's original __closure__
    to find what the variable was bound to when the policy was captured.
    """
    # No closure means no outer bindings at all - nothing to look up
    if not hasattr(policy_func, "__closure__") or not policy_func.__closure__:
        return None
    # Build name -> live_value mapping from the policy's closure cells
    outer = dict(zip(
        policy_func.__code__.co_freevars,
        (c.cell_contents for c in policy_func.__closure__),
    ))
    return outer.get(name)


def _make_cell(value: Any) -> Any:
    """Create a closure cell holding value (Python 3.10+ compatible)."""
    # Capture value in a trivial lambda, then steal its pre-built cell.
    # No types.CellType needed - avoids the 3.12+ only API.
    return (lambda _: value).__closure__[0]


def _build_policy_cell(name: str, args: dict, policy_func: Callable, agent=None) -> Any:
    """Build a closure cell pre-populated with the named argument value."""
    # The 'self' freevar is a special case: use the current agent instance, not the stale binding from decoration time
    if name == "self" and agent is not None:
        return _make_cell(agent)
    # For other names: prefer the tool-call argument value
    if name in args:
        value = args[name]
    else:
        # Fall back to the policy's original enclosing scope
        value = _find_outer_binding(name, policy_func)
    return _make_cell(value)


def _register_tool_policy_for(
    policies: dict[str, dict[str, Callable]],
    tool_name: str,
    method: Callable,
) -> None:
    # Capture the nested tool_policy from the @tool method, if present
    policy_func = getattr(method, "_tool_policy", None)
    if policy_func is None:
        return
    policies.setdefault(tool_name, {})["_nested"] = policy_func


async def _tool_policy_dispatcher(agent, ctx: dict) -> bool | tuple[bool, str] | None:
    """Policy-executor hook for on_tool_call.

    Looks up ctx["tool_name"] in agent._oap_tool_policies and evaluates each
    policy in order, short-circuiting on the first DENIED vote. Supports
    async policies - awaitable results are resolved before evaluating the vote.
    A policy may return False (deny), a string (deny with reason), or True (approve).
    Returns True/False/None (merged by the outer hook chain) or None if no
    policies are registered (IGNORED).
    """
    # No tool name means no policy can apply - this hook declines
    tool_name = ctx.get("tool_name")
    if not tool_name:
        return None

    # No policy registered for this tool - IGNORED, outer chain decides
    tool_policies = agent._oap_tool_policies.get(tool_name)
    if not tool_policies:
        return None

    # Evaluate each policy in order; short-circuit on first DENIED
    agent_name = agent.__class__.__name__
    vote = None
    for handle, policy_func in tool_policies.items():
        try:
            _logger.debug(
                "[tool_policy] agent=%s policy=%s handle=%s tool=%s arguments=%s",
                agent_name,
                "nested" if hasattr(policy_func, "_tool_policy_freevars") else "external",
                handle,
                tool_name,
                ctx.get("arguments", {}),
            )
            if hasattr(policy_func, "_tool_policy_freevars"):
                # Nested policy: read freevars from policy function, pre-populate closure
                freevar_names = policy_func._tool_policy_freevars
                args = ctx.get("arguments", {})
                cells = tuple(
                    _build_policy_cell(name, args, policy_func, agent)
                    for name in freevar_names
                )
                policy_fn = types.FunctionType(
                    policy_func.__code__,
                    policy_func.__globals__,
                    policy_func.__name__,
                    policy_func.__defaults__,
                    cells,
                )
                result = policy_fn()
            else:
                # External policy: called with (agent, tool_name, arguments)
                result = policy_func(agent, tool_name, ctx.get("arguments", {}))

            # Async policies may await internally - resolve the coroutine here
            if inspect.isawaitable(result):
                result = await result
        except Exception as exc:
            # Log the error and continue to the next policy
            _logger.error(
                "tool_policy agent=%s handle=%s tool=%s raised %s: %s",
                agent_name,
                handle,
                tool_name,
                type(exc).__name__,
                exc,
            )
            continue

        _logger.debug(
            "[tool_policy] agent=%s handle=%s tool=%s result=%s",
            agent_name,
            handle,
            tool_name,
            result,
        )
        # DENIED short-circuits immediately - a single denial is conclusive.
        # A string is treated as a denial with the string as the reason.
        if result is False:
            return False
        if isinstance(result, str):
            return (False, result)

        # Approved - record the vote, keep checking remaining policies
        if result is True:
            vote = True

    return vote


def _collect_oap_config(cls: type) -> dict[str, Any]:
    """Collect and merge OAP config from all classes in the MRO that directly inherit from AgenticObject.

    Mirrors the reverse-MRO iteration pattern used in _build_system_prompt. Collects the union of
    all imports, merges import_aliases, and ORs all boolean flags across the
    diamond hierarchy so that a class D(B, C) where both B and C define
    @agentic_object with different imports gets all of them combined.
    """
    from peteos.oap.agentic_registry import _is_oap_object

    imports: set[object] = set()
    import_aliases: dict[str, str] = {}
    allow_code_execution = False
    allow_media_access = False
    invoke_sub_agents = False
    define_functions = False
    for c in cls.__mro__:
        if c in (AgenticObject, object):
            continue
        if not _is_oap_object(c):
            continue
        cfg = getattr(c, "_oap_config", None)
        if cfg:
            allow_code_execution |= cfg.get("allow_code_execution", False)
            allow_media_access |= cfg.get("allow_media_access", False)
            invoke_sub_agents |= cfg.get("invoke_sub_agents", False)
            define_functions |= cfg.get("define_functions", False)
            imports.update(cfg.get("imports", []))
            import_aliases.update(cfg.get("import_aliases", {}))
    return {
        "allow_code_execution": allow_code_execution,
        "allow_media_access": allow_media_access,
        "invoke_sub_agents": invoke_sub_agents,
        "define_functions": define_functions,
        "imports": list(imports),
        "import_aliases": import_aliases,
    }


def _try_context_reduction(
    context: Context,
    max_context: float,
    max_output: int,
    reserve: int,
) -> Context | None:
    """Attempt context reduction: strip_thinking() first, then rolling_token_window.

    Returns the reduced Context, or None if no reduction is needed or possible.
    """
    budget = int(max_context - reserve - max_output)
    if budget < 0:
        return None

    reduced = context.strip_thinking()
    if reduced.total_token_count() + max_output <= max_context - reserve:
        return reduced

    return context.rolling_token_window(budget)


def _context_reduction_hook(runner, context: Context) -> None:
    """Proactively reduce context before sending to the chatbot if it would exceed the model's limits."""
    cfg = runner._chatbot._config
    max_context = cfg.max_context_limit
    if max_context == float("inf"):
        return

    context_size = context.total_token_count()
    max_output = cfg.max_tokens
    reserve = cfg.context_reduction_reserve

    if context_size + max_output <= max_context - reserve:
        return

    reduced = _try_context_reduction(context, max_context, max_output, reserve)
    if reduced is not None:
        runner.session.set_active_context(reduced)


def _on_truncation_hook(runner, counter: int, max_retries: int) -> None:
    """Reactively reduce context when the LLM returns a truncated response.

    Fires on every truncation. Uses the calibrated max_context to attempt
    reduction before the next retry. Does not act on the counter - retry
    control remains with the runner.
    """
    cfg = runner._chatbot._config
    max_context = cfg.max_context_limit
    if max_context == float("inf"):
        return

    reduced = _try_context_reduction(
        runner._session.active_context,
        max_context,
        cfg.max_tokens,
        cfg.context_reduction_reserve,
    )
    if reduced is not None:
        runner.session.set_active_context(reduced)


@dataclass
class RestoreHook:
    """A hook run during instance restoration, with ordering via dependencies."""
    callable_: Callable
    dependencies: list[str]  # names of other RestoreHooks that must run before this one


class AgenticObject:
    """ """

    __doc__ = prompts.AGENTIC_OBJECT_PROMPT

    def __init_subclass__(cls, **kwargs) -> None:
        super().__init_subclass__(**kwargs)
        AgenticObjectRegistry.register(cls)

    def __init__(self, name: str | None = None, *, persistent: bool = True) -> None:
        super().__init__()

        # Initialize the serializable (the OAP state) part of the object.
        self._oap_json: dict[str, Any] = {
            "class": _class_info(self.__class__),
            "name": name or str(uuid.uuid4()),
            "persistent": persistent,
            "thread_store": {},
            "auto_approve_tools": [],
        }

        # Persist OAP state to disk (unless already present)
        if self._oap_json["persistent"]:
            inst_dir = self.instance_dir
            inst_dir.mkdir(parents=True, exist_ok=True)
            json_path = inst_dir / "agentic_object.json"
            if not json_path.exists():
                atomic_write_text(json_path, json.dumps(self._oap_json, indent=2))

        self._oap_restore_hooks: dict[str, RestoreHook] = {}
        self._register_restore_hook(
            "_restore_agentic_object",
            _restore_agentic_object,
            dependencies=None,
        )
        self._oap_role: Role = AgenticObjectRegistry.create_role(self.__class__.__name__)
        self._inject_code_exec_section()
        self._oap_lock: asyncio.Lock = asyncio.Lock()
        self._oap_tool_manager: ToolManager = ToolManager()
        self._oap_current_output_schema: type | None = None
        self._oap_system_prompt_hooks: dict[str, Callable[[], str]] = {}
        self._oap_runner_store: dict[str, Runner] = {}
        self._oap_session_store: dict[str, Session] = {}
        self._oap_local_hooks: dict[str, list[Callable]] = {
            "before_send_to_chatbot": [_context_reduction_hook],
            "on_truncation": [_on_truncation_hook],
        }
        self._oap_tool_policies: dict[str, dict[str, Callable]] = {}
        self._oap_runner_hooks: dict[str, dict[str, Callable]] = {
            "policy": {
                "on_tool_call": _tool_policy_dispatcher,
            },
        }
        self._register_tools()
        self._register_output_schema_hook()
        self._oap_sandbox_builder: SandboxBuilder = self._init_sandbox_builder(_collect_oap_config(self.__class__))
        self._register_sandbox_tool()
        self._register_media_tool()
        self._oap_agent: Agent = self._create_agent()
        tool_names = [t.name for t in self._oap_tool_manager.get_tool_list()]
        _logger.debug("Registered tools for %s: %s", self.__class__.__name__, tool_names)

    def _register_restore_hook(
        self,
        name: str,
        callable_: Callable,
        dependencies: list[str] | None = None,
    ) -> None:
        """Register a hook to be called during instance restoration.

        The hook is stored in _oap_restore_hooks and fired by restore() in
        topological dependency order. Raises KeyError if name is already registered.
        """
        # Guard: reject name collision - silent registration hides bugs.
        if name in self._oap_restore_hooks:
            raise KeyError(f"restore hook '{name}' already registered.")

        # Commit the hook under its unique name with its dependency list.
        self._oap_restore_hooks[name] = RestoreHook(
            callable_=callable_,
            dependencies=dependencies if dependencies is not None else [],
        )

    async def restore(self) -> None:
        """Run all registered restore hooks in dependency order on this instance.

        Hooks are topologically sorted (Kahn's algorithm) so that every
        dependency runs before the hook that depends on it. Cycles raise
        ValueError.
        """
        hooks = self._oap_restore_hooks
        if not hooks:
            return

        # Compute in-degree: number of unsatisfied dependencies per hook
        in_degree: dict[str, int] = {
            name: len(h.dependencies) for name, h in hooks.items()
        }
        # Start with all zero-dependency hooks
        queue = [name for name, deg in in_degree.items() if deg == 0]
        ordered: list[str] = []

        # Kahn's algorithm: repeatedly pick a zero-in-degree node, emit it,
        # then decrement the in-degree of each dependent - enqueue dependents
        # whose in-degree just hit zero
        while queue:
            name = queue.pop(0)
            ordered.append(name)

            # Decrement dependents' in-degree; enqueue if now zero
            for other_name, hook in hooks.items():
                if name in hook.dependencies:
                    in_degree[other_name] -= 1
                    if in_degree[other_name] == 0:
                        queue.append(other_name)

        # Anything left = cycle
        if len(ordered) != len(hooks):
            cyclic = set(hooks) - set(ordered)
            raise ValueError(f"RestoreHook cycle detected: {cyclic}")

        # Execute in topological order, passing self so hooks know their target
        for name in ordered:
            result = hooks[name].callable_(self)
            if inspect.isawaitable(result):
                await result

    def _create_agent(self) -> Agent:
        """Create an Agent wired to this object's role and tool_manager."""
        # Auto-approve all registered tools so they pass Runner.add_tool_call()
        for t in self._oap_tool_manager.get_tool_list():
            self._oap_json["auto_approve_tools"].append(t.name)
        return Agent(
            self._oap_role,
            self._oap_tool_manager,
        )

    def _register_tools(self) -> None:
        """Register @tool-decorated methods from this class and its parents."""
        registered: set[str] = set()
        for cls in self.__class__.__mro__:
            for name, method in cls.__dict__.items():
                if callable(method) and hasattr(method, "_tool_name"):
                    tool_name = method._tool_name
                    if tool_name not in registered:
                        registered.add(tool_name)
                        t = Tool(
                            name=tool_name,
                            description=method._tool_description or "",
                            func=getattr(self, name),
                        )
                        self._oap_tool_manager.register_tool(t)
                        _register_tool_policy_for(self._oap_tool_policies, tool_name, method)

    def register_tool_policy(
        self, tool_name: str, policy: Callable, handle: str | None = None
    ) -> str:
        # Validate the policy is a callable with the required signature.
        if not callable(policy):
            raise TypeError(f"policy for '{tool_name}' must be callable, got {type(policy).__name__}")
        try:
            sig = inspect.signature(policy)
        except (TypeError, ValueError):
            raise TypeError(f"policy for '{tool_name}' must be a callable with signature (agent, tool_name, arguments)")

        # Extract the parameter names for the arity check below.
        required_params = ["agent", "tool_name", "arguments"]
        params = list(sig.parameters.keys())

        # Reject var-positional or var-keyword - dispatcher passes 3 kwargs.
        if len(params) < 3 or any(
            p not in sig.parameters
            or sig.parameters[p].kind
            in (inspect.Parameter.VAR_KEYWORD, inspect.Parameter.VAR_POSITIONAL)
            for p in required_params
        ):
            raise TypeError(
                f"policy for '{tool_name}' must have parameters agent, tool_name, and "
                f"arguments (positional or keyword, not *args or **kwargs)"
            )

        # Resolve the policy sub-dict for this tool, allocating one if absent.
        # The sub-dict feeds _tool_policy_dispatcher on the on_tool_call hook point
        # when the runner evaluates tool approvals - see _start_session() for wiring.
        policies = self._oap_tool_policies.setdefault(tool_name, {})

        # Resolve the handle. Caller-provided takes precedence; None triggers generation.
        if handle is None:
            # Loop until we find a UUID not in use for this tool.
            while True:
                handle = str(uuid.uuid4())
                if handle not in policies:
                    break

        # Reject a handle already occupied on this tool - ambiguous.
        elif handle in policies:
            raise KeyError(f"handle '{handle}' already registered for tool '{tool_name}'")

        # Commit the policy under its handle. Visible to dispatcher on next on_tool_call for this tool.
        policies[handle] = policy

        return handle

    def deregister_tool_policy(self, tool_name: str, handle: str) -> None:
        # Remove the policy registered under handle for tool_name
        if handle == "_nested":
            raise KeyError("cannot deregister the nested policy for a tool; remove the policy from the @tool decorator instead")
        policies = self._oap_tool_policies.get(tool_name)
        if policies is None or handle not in policies:
            raise KeyError(f"handle '{handle}' not found for tool '{tool_name}'")
        del policies[handle]

    def register_runner_hook(
        self,
        name: str,
        hook_point: str,
        callback: Callable,
        apply_to_existing: bool = True,
    ) -> None:
        # Raise if a hook is already registered for this (name, hook_point) pair.
        existing = self._oap_runner_hooks.get(name, {}).get(hook_point)
        if existing is not None:
            raise KeyError(f"hook already registered for '{name}' / '{hook_point}'")

        # Store the callback for this (name, hook_point) pair.
        self._oap_runner_hooks.setdefault(name, {})[hook_point] = callback

        # Apply to all currently running runners, each wrapped with self bound.
        # The wrapper bridges the runner/engine layer - runner calls with
        # (runner, *args) but the custom hook expects (self, runner, *args).
        if apply_to_existing:
            for runner in self._oap_runner_store.values():
                # Detect and warn if a hook was already set on this runner.
                if runner.hooks.get(hook_point):
                    _logger.error(
                        "register_runner_hook: overwriting existing hook for '%s' / '%s' on runner %s",
                        name, hook_point, runner.session_uuid,
                    )
                runner.hooks[name, hook_point] = [lambda *a, _cb=callback: _cb(self, *a)]

    def unregister_runner_hook(
        self,
        name: str,
        hook_point: str,
        revoke_from_existing: bool = True,
    ) -> None:
        # Raise if the (name, hook_point) pair has no hooks registered.
        hook_list = self._oap_runner_hooks.get(name, {}).get(hook_point)
        if hook_list is None:
            raise KeyError(f"no hooks found for '{name}' / '{hook_point}'")

        # Clear the hook for this (name, hook_point) pair.
        del self._oap_runner_hooks[name][hook_point]

        # Revoke from all currently running runners.
        if revoke_from_existing:
            for runner in self._oap_runner_store.values():
                runner.hooks[name, hook_point].clear()

    def _register_output_schema_hook(self) -> None:
        """Register the output schema system prompt hook."""
        self._oap_system_prompt_hooks["output_schema"] = self._output_schema_hook

    def _output_schema_hook(self) -> str:
        """System prompt hook: returns formatted output schema description."""
        output_schema = self._oap_current_output_schema
        if output_schema is None or output_schema is Any:
            return ""
        desc = get_schema_description(output_schema)
        json_schema, doc_entries = desc
        schema_block = format_schema_for_prompt(json_schema, doc_entries)
        return f"To finish your turn of the conversation, call the produce_output tool with the answer argument satisfying the following schema:\n{schema_block}"

    def _inject_code_exec_section(self) -> None:
        """Replace {python_exec_section} placeholder with the python_exec guidance.

        Injects the content at init time so no deferred hook is needed.
        """
        config = _collect_oap_config(self.__class__)
        if not config.get("allow_code_execution", False):
            self._oap_role.system_prompt = self._oap_role.system_prompt.replace(
                "{python_exec_section}", ""
            )
            return
        imports = config.get("imports")
        imports_str = ""
        if imports:
            mods_list = ", ".join(
                m.__name__ if hasattr(m, "__name__") else str(m) for m in imports
            )
            imports_str = f"\nAvailable modules: {mods_list}."
        exec_block = prompts.PYTHON_EXEC_PROMPT.format(modules_section=imports_str)
        self._oap_role.system_prompt = self._oap_role.system_prompt.replace(
            "{python_exec_section}", exec_block
        )

    def _register_sandbox_tool(self) -> None:
        """Register python_exec tool when allow_code_execution is enabled on the class or any ancestor."""
        config = _collect_oap_config(self.__class__)
        if not config.get("allow_code_execution", False):
            return

        description = self._oap_sandbox_builder.build_sandbox_description()
        self._oap_tool_manager.register_tool(
            Tool(
                name="python_exec",
                description=description,
                func=self._python_exec,
            )
        )

    def _register_media_tool(self) -> None:
        """Register read_media tool when allow_media_access is enabled on the class or any ancestor."""
        config = _collect_oap_config(self.__class__)
        if not config.get("allow_media_access", False):
            return
        self._oap_tool_manager.register_tool(
            Tool(
                name="read_media",
                description="Read a local media file (image, video, PDF) or fetch one from a URL. The content is provided as user message.",
                func=self._read_media,
            )
        )

    def _python_exec(self, function: str, runner: Runner) -> str:
        """Protected tool: executes sandboxed Python code."""
        return self._call_sandboxed(function, runner=runner)

    def _gather_sandbox_members(self) -> dict[str, Callable]:
        """Collect all @tool/@sandbox decorated member functions of this object.

        Walks the MRO and the instance __dict__ to find methods decorated
        with @tool or @sandbox, returning them as a dict mapping sandbox
        name to bound method. Each returned callable is already bound -
        self is stripped from the signature so the caller receives a
        ready-to-call function taking only the remaining parameters.
        The instance __dict__ takes precedence over class-level methods,
        shadowing for that particular instance.
        """
        members: dict[str, Callable] = {}

        def _register(name: str, method: Callable) -> None:
            sandbox_name = getattr(method, "_sandbox_name", None) or getattr(method, "_tool_name", None)
            if sandbox_name is None:
                return
            members[sandbox_name] = getattr(self, name)

        for cls in self.__class__.__mro__:
            for method_name, method in cls.__dict__.items():
                if callable(method):
                    _register(method_name, method)
        for method_name, method in self.__dict__.items():
            if callable(method):
                _register(method_name, method)
        return members

    def _describe_sandbox_methods(self) -> list[dict]:
        """Build a structured catalog of all @tool/@sandbox member functions for documentation.

        Returns a list of dicts, one per method, with name, parameters, return type, and docstring.
        Suitable for use by a DocumentationProvider to render into a TextBuffer.
        """
        import asyncio
        import inspect

        members = self._gather_sandbox_members()
        catalog: list[dict] = []
        for name, method in members.items():
            try:
                sig = inspect.signature(method)
            except (ValueError, TypeError):
                sig = None
            doc = (method.__doc__ or "").strip()
            params: list[dict] = []
            returns = "unknown"
            is_async = asyncio.iscoroutinefunction(method)
            if sig:
                return_annotation = sig.return_annotation
                if return_annotation is not inspect.Parameter.empty:
                    returns = getattr(return_annotation, "__name__", str(return_annotation))
                for param_name, param in sig.parameters.items():
                    if param_name == "self":
                        continue
                    ptype: str = "any"
                    if param.annotation is not inspect.Parameter.empty:
                        ptype = getattr(param.annotation, "__name__", str(param.annotation))
                    params.append({
                        "name": param_name,
                        "type": ptype,
                        "required": param.default is inspect.Parameter.empty,
                        "default": param.default if param.default is not inspect.Parameter.empty else None,
                    })
            catalog.append({
                "name": name,
                "parameters": params,
                "returns": returns,
                "doc": doc,
                "is_async": is_async,
            })
        return catalog

    def _init_sandbox_builder(self, config: dict[str, Any]) -> SandboxBuilder:
        """Create and initialize a SandboxBuilder with builtins and imports.

        Args:
            config: MRO-merged OAP config dict.

        Returns:
            A configured SandboxBuilder ready for further configuration.
        """
        builder = SandboxBuilder("instance")
        builder.add_safe_builtins()

        # Imports from config (MRO-merged).
        builder.add_imports(config.get("imports", []), config.get("import_aliases"))

        # All @tool/@sandbox decorated member functions from MRO + instance __dict__.
        members = self._gather_sandbox_members()
        builder.add_proxies(members)

        return builder

    def _create_sandbox_builder(
        self,
        config: dict[str, Any],
        runner: "Runner | None",
    ) -> SandboxBuilder:
        """Create and configure a SandboxBuilder for session sandbox code.

        Args:
            config: MRO-merged OAP config dict.
            runner: The runner (injected by the execution environment).

        Returns:
            A configured SandboxBuilder ready for :meth:`build`.
        """
        builder = SandboxBuilder("session", base=self._oap_sandbox_builder)

        # add proxies for produce_output, produce_error and invoke tools but with runner registered already
        def _produce_output(answer: Any) -> str | None:
            _logger.debug("build_session_sandbox: _produce_output wrapper called, runner=%s", runner)
            return self._produce_output(answer, runner=runner)

        def _produce_error(message: Any) -> str:
            return self._produce_error(message, runner=runner)  # type: ignore[arg-type]

        builder.add_proxy("produce_output", _produce_output)
        builder.add_proxy("produce_error", _produce_error)

        if config.get("invoke_sub_agents", False):
            parent_ptid = runner.state.get("_persistent_thread_id") if runner else None
            parent_hooks = runner.session._user_hook_owners.get("transitive", {}) if runner and runner.session else {}

            def _invoke(
                target,
                prompt,
                output_schema=None,
                persistent=False,
                timeout=None,
            ):
                ptid = parent_ptid if persistent else None

                def _run():
                    _loop = asyncio.new_event_loop()
                    try:
                        return _loop.run_until_complete(
                            target.invoke_agent(
                                prompt=prompt,
                                output_schema=output_schema,
                                timeout=timeout,
                                persistent_thread_id=ptid,
                                hooks=parent_hooks,
                            )
                        )
                    finally:
                        _loop.close()

                with concurrent.futures.ThreadPoolExecutor(max_workers=1) as executor:
                    return executor.submit(_run).result()

            builder.add_proxy("invoke", _invoke)

        return builder

    def _call_sandboxed(
        self,
        code: str,
        runner: Runner,
        *args: Any,
        **kwargs: Any,
    ) -> str:
        """Compile code in an exec-level sandbox and invoke the matching function.

        Creates a SandboxBuilder with the runner's session-level sandbox as base,
        compiles the code, finds the matching member function by args/kwargs,
        calls it, and returns the result.
        """
        session_builder = runner.sandbox_builder
        if session_builder is None:
            raise ValueError(
                f"Session sandbox builder not set on runner - "
                "ensure _start_session was called before sandboxed execution"
            )
        builder = SandboxBuilder("exec", base=session_builder)
        entries = builder.add_source_code(code)

        # Find matching function by arg/kwargs count
        n = len(args) + len(kwargs)
        matching: list[str] = []
        for name, params in entries:
            param_count = len(params)
            if param_count == n:
                matching.append(name)

        if len(matching) != 1:
            raise ValueError(
                f"expected exactly one function, found {len(matching)}: {matching}"
            )

        sandbox = builder.get_sandbox()
        func = getattr(sandbox, matching[0])
        return func(*args, **kwargs)

    @tool(
        name="produce_output",
        description=(
            "Produce the desired output and signal your final answer. "
            "Pass the answer matching the output schema."
        )
    )
    def _produce_output(self, answer: Any, runner: Runner) -> str | None:
        """Protected tool: signals the agent has produced its final answer.

        Validates the answer against the current output schema. If validation
        fails, returns an error message the agent can use to correct its
        tool call.

        Args:
            answer: The result as a structured value (dict, list, or scalar).
            runner: The runner (injected by the execution environment).

        Returns:
            "OK" on success, or an error message the agent can fix.
        """
        if runner is None:
            _logger.debug("_produce_output: runner is None")
            return "Error: runner not available."
        try:
            parsed = relaxed_parse_data(answer, self._oap_current_output_schema)
        except ValueError as e:
            attempts = runner.state.get("_oap_output_attempts") + 1
            max_attempts = self._oap_role.max_output_attempts
            if attempts >= max_attempts:
                _logger.error(
                    "invoke_agent[%s]: max output attempts hit after %d turns without calling produce_output or produce_error (limit=%d)",
                    self.__class__.__name__, attempts, max_attempts,
                )
                runner.set_critical_error(RuntimeError(
                    f"Agent exceeded max output attempts ({max_attempts}) by finishing steps without successfully calling `produce_output` or `produce_error`"
                ))
                return None
            runner.state.force_set("_oap_output_attempts", attempts)

            output_schema = self._oap_current_output_schema

            desc = get_schema_description(output_schema)
            json_schema, doc_entries = desc
            schema_block = format_schema_for_prompt(json_schema, doc_entries)
            hint = f"Expected answer matching schema format:\n{schema_block}"
            return f"{e}\n{hint}"

        try:
            if runner.state.get("_oap_produced_data"):
                runner.state.delete("_oap_produced_data")
            runner.state.create("_oap_produced_data", answer)
            _logger.debug(
                "_produce_output: wrote to runner %s, _oap_produced_data=%s",
                runner.session_uuid, parsed,
            )
        except ValueError as e:
            return f"Error: {e}"
        return None

    async def _read_media(self, src: str, runner: Runner) -> str:
        """Tool: load a media file and queue it back to the agent's runner.

        Reads the file from disk or fetches from a URL, encodes it as a
        ContentPart (image/video/pdf), and queues a new user message into
        the runner's event queue. The runner loop will drain this message
        and add it to chat history before the next LLM call.

        Args:
            src: Local file path or HTTP(S) URL to the media file.
            runner: The runner (injected by the execution environment).

        Returns:
            Confirmation message with file info.
        """
        from peteos.conversation import ContentPart, Message

        if runner is None:
            return "Error: runner not available."

        from peteos.conversation.media import create_media_content_part_async
        media_part = await create_media_content_part_async(src, timeout=30.0)

        queued_msg = Message.create(
            role="user",
            content_parts=[
                ContentPart.create_text(f"Media loaded from {src}."),
                media_part,
            ],
        )
        await runner.queue_message(queued_msg)
        _logger.debug("_read_media: queued media from %s for runner %s", src, runner.session_uuid)
        return f"OK: media queued from {src}"

    async def _send_media(self, data: bytes, mime_type: str, runner: Runner, *, text: str | None = None) -> None:
        """Send in-memory media bytes as a user message to the runner.

        Encodes the bytes as base64, creates a ContentPart, and queues it
        as a user message in the runner's event queue. Useful for passing
        media captured from cameras, memory, or other non-file sources.

        Args:
            data: Raw media bytes (e.g. JPEG/PNG file data).
            mime_type: MIME type of the media (e.g. "image/jpeg", "video/mp4").
            runner: The runner (injected by the execution environment).
            text: Optional text message to include alongside the media.
        """
        from peteos.conversation import ContentPart, Message

        if runner is None:
            return

        from peteos.conversation.media import create_media_content_part_async
        media_part = await create_media_content_part_async(data, mime_type=mime_type)

        msg_text = text or "Media sent."
        queued_msg = Message.create(
            role="user",
            content_parts=[
                ContentPart.create_text(msg_text),
                media_part,
            ],
        )
        await runner.queue_message(queued_msg)
        _logger.debug("_send_media: queued media (type=%s) for runner %s", mime_type, runner.session_uuid)

    @tool(name="produce_error", description="Signal that you could not produce the requested output. Pass an error message explaining why (e.g., missing required data or an invalid state).")
    def _produce_error(self, message: Any, runner: Runner = None) -> str | None:
        """Protected tool: signals the agent could not fulfill the task.

        Writes the error message to the runner's SessionState so that
        invoke_agent returns an Error object.

        Args:
            message: Human-readable error explanation.
            runner: The runner (injected by the execution environment).

        Returns:
            "OK" on success, or an error message if the runner is missing.
        """
        if runner is None:
            return "Error: runner not available."
        try:
            runner.state.create("_oap_error", message)
        except ValueError as e:
            return f"Error: {e}"
        return None

    async def acquire(self, timeout: float | None = None) -> None:
        """Acquire the invocation lock.

        Awaits until the lock is available or timeout expires.
        The lock serializes concurrent `invoke()` calls on the same object
        to prevent race conditions from interleaved @tool method calls.

        Args:
            timeout: Maximum seconds to wait. `None` = block indefinitely.

        Raises:
            TimeoutError: Lock not acquired within timeout.
        """
        if timeout is None:
            await self._oap_lock.acquire()
        else:
            try:
                await asyncio.wait_for(self._oap_lock.acquire(), timeout=timeout)
            except asyncio.TimeoutError:
                _logger.error(
                    "Could not acquire invocation lock for %s within %.1fs",
                    self.__class__.__name__,
                    timeout,
                )
                raise TimeoutError(
                    f"Could not acquire invocation lock within {timeout}s"
                )

    async def release(self) -> None:
        """Release the invocation lock.

        Must be called exactly once for each successful `acquire()`.
        Called via try/finally in `invoke()` to guarantee release even on error.

        Raises:
            RuntimeError: Lock is not held by the calling coroutine.
        """
        self._oap_lock.release()

    @property
    def agent(self) -> Agent | None:
        """The Agent instance used for LLM invocations."""
        return self._oap_agent

    @property
    def role(self) -> Role:
        """The Role used for this object's invocations."""
        return self._oap_role

    @property
    def persistent(self) -> bool:
        """Whether this object persists its state to disk."""
        return self._oap_json["persistent"]

    @persistent.setter
    def persistent(self, value: bool) -> None:
        self._oap_json["persistent"] = value

    @property
    def name(self) -> str:
        """The instance name, set at construction time."""
        return self._oap_json["name"]

    @classmethod
    def get_current_session_uuid(cls) -> str | None:
        """Return the session UUID of the Runner.run() that is currently active on the call stack.

        Returns None if no Runner.run() frame is on the stack (i.e., called outside a
        Runner context).

        Returns:
            The session UUID string, or None.
        """
        # Read the current context from the call stack.
        ctx = Runner.getContext()
        if ctx is None:
            return None

        # Return the session UUID from the context.
        return ctx.get("session_uuid")

    def get_current_thread_id(self) -> str | None:
        """Return the persistent_thread_id for the Runner.run() that is currently active.

        Returns None if no Runner.run() frame is on the stack or if the session UUID
        is not registered in the thread_store.

        Returns:
            The persistent_thread_id string, or None.
        """
        # Resolve the current session UUID from the call stack.
        session_uuid = self.get_current_session_uuid()
        if session_uuid is None:
            return None

        # Walk the thread_store to find the matching persistent_thread_id.
        for persistent_thread_id, stored_uuid in self._oap_json["thread_store"].items():
            if stored_uuid == session_uuid:
                return persistent_thread_id

        return None

    async def start_runner(self, persistent_thread_id: str) -> Runner:
        """Start (or resume) a runner for a persistent thread.

        Loads the session, starts it, registers the runner in runner_store.
        Raises KeyError if the thread has no restored session.
        """
        # Look up the session UUID for this thread from the thread_store
        stored_uuid = self._oap_json["thread_store"].get(persistent_thread_id)
        if stored_uuid is None:
            raise KeyError(f"No session found for persistent_thread_id: {persistent_thread_id}")

        # Retrieve the restored session from the session store
        session = self._oap_session_store.get(stored_uuid)
        if session is None:
            raise KeyError(f"Session {stored_uuid} not in session_store")

        # Start the runner for this session and register it in the runner store
        runner = await self._start_session(session)
        self._oap_runner_store[persistent_thread_id] = runner

        # Return the started runner so callers can attach channels to it
        return runner

    async def create_thread(self, persistent_thread_id: str | None = None) -> Session:
        """Create a persistent thread without invoking the agent.

        Creates the session, registers the system prompt hooks, pre-warms the
        runner, and registers everything in the thread stores. The thread store
        is persisted to disk. Unlike invoke_agent, no prompt is processed and
        no cognition runs -- the thread is only materialized.

        Args:
            persistent_thread_id: The caller-supplied thread id to register.
                When None, the session's own uuid keys the thread (anonymous).

        Returns:
            The newly created Session.

        Contracts:
            - Does not acquire the invocation lock -- thread registration is
              additive state manipulation and safe to run concurrently with
              an active invocation on a different thread.
            - Overrides an existing thread_store entry for the same id.
        """
        # Create the session and register the system prompt hooks on it.
        session = await self._oap_agent.create_session()
        system_prompt_msg = session.active_context.system_prompt_message
        for name, callback in self._oap_system_prompt_hooks.items():
            session.register_hook(system_prompt_msg, name, callback)

        # Pre-warm the runner so channels can attach without a wake-up call.
        runner = await self._start_session(session)

        # Register the session under the thread id -- the session's own uuid
        # keys anonymous threads -- and persist.
        key = persistent_thread_id if persistent_thread_id is not None else str(session.uuid)
        self._oap_json["thread_store"][key] = session.uuid
        self._oap_runner_store[key] = runner
        self._oap_session_store[str(session.uuid)] = session

        # Persist the updated thread_store to disk
        _persist_oap_json(self)

        return session

    @property
    def instance_dir(self) -> Path:
        """The directory for this object's persisted state (derived from INSTANCES_DIR/name/)."""
        return ConfigManager.resolve_path(f"{{INSTANCES_DIR}}/{self._oap_json["name"]}/")

    def _select_chatbot(self, runner: Runner) -> ChatBot | None:
        """Resolve the chatbot for a runner from the model priority ladder.

        The ladder is assembled from the sources only this layer sees - the
        session's whitelist, the object's own whitelist, and the class role's
        model pattern - and resolved against the registry's offer. The levels
        merge per model: a model takes its priority from the highest level
        that names it. None means no model matched any level (hard stop);
        the runner applies the policy for that case.

        Args:
            runner: The runner requesting a chatbot for its next send.

        Returns:
            The resolved ChatBot, or None when no model is viable.
        """
        offer = ChatBotManager.list_available()
        ladder = [
            runner.session.model_priorities,
            self._oap_json.get("model_priorities"),
            runner.agent.role.model,
        ]
        return resolve_chatbot(offer, ladder)

    async def _start_session(self, session: Session) -> Runner:
        """Create a runner for the session, optionally restore EE state, and start the loop."""
        # Create the runner and configure it with the agent and auto-approve list.
        runner = Runner(self._oap_agent, session)
        runner._execution_environment.auto_approve_tools = list(self._oap_json["auto_approve_tools"])

        # Apply all custom hooks to this runner, each wrapped with self bound.
        # The wrapper bridges the gap: the runner calls with (runner, *args) but
        # the custom hook expects (self, runner, *args) so we inject self.
        for name, hook_dict in self._oap_runner_hooks.items():
            for hook_point, callback in hook_dict.items():
                runner.hooks[name, hook_point] = [lambda *a, _cb=callback: _cb(self, *a)]

        # The object owns chatbot selection for its runners: the hook assembles
        # the model priority ladder - session, object, class - and resolves it
        # against the registry's offer.
        runner.hooks["chatbot-selection", "select_chatbot"] = [self._select_chatbot]

        # We build and attach the sandbox for tool execution.
        runner.sandbox_builder = self._create_sandbox_builder(
            _collect_oap_config(self.__class__), runner
        )
        runner.sandbox = runner.sandbox_builder.get_sandbox(freeze_namespaces=False)

        # Check whether a message_in_process anchor is present - if so, the
        # runner was mid-processing an assistant message (e.g. crashed during
        # approval or execution). We restore the EE state from the persisted
        # context so the runner resumes from where it left off.
        context = session.active_context
        if context.has_anchor("message_in_process"):
            await runner._process_assistant_message(context)

        # Start the runner loop and mark the session as active.
        await runner.start()
        session.is_active = True
        return runner

    async def invoke_agent(
        self,
        prompt: str,
        output_schema: type | None = None,
        persistent_thread_id: str | None = None,
        timeout: float | None = None,
        image: str | None = None,
        hooks: dict[str, list[Callable]] | None = None,
        origin: str = "invoke_agent",
    ) -> Any:
        """Invoke this object's agent.

        Acquires the invocation lock, creates or reuses a Session and Runner,
        queues the prompt, waits for produce_output (via after_step hook),
        extracts structured output, then releases the lock.

        Args:
            prompt: Task description for the agent.
            output_schema: Expected return type (dataclass, etc.).
            persistent_thread_id: If set, reuses or creates a persistent
                session keyed by this ID. If None, creates a transient
                session destroyed after the invocation.
            timeout: Maximum seconds to wait for the invocation lock.
            image: Optional local file path or HTTP(S) URL to attach an image
                to the prompt. The image is base64-encoded and sent alongside
                the text prompt.
            hooks: Optional dictionary of hook names to lists of callables.
                These hooks are stored on the session for the duration of the
                invocation and forwarded recursively to sub-agents.
            origin: Origin string to stamp on content parts (default "invoke_agent").

        Returns:
            Structured output, Error object, or raises Exception.

        Raises:
            ValueError: No _oap_agent set.
            TimeoutError: Lock not acquired within timeout.
        """
        # --- Gatekeeper checks ---
        if self._oap_agent is None:
            raise ValueError("No Agent available")
        _logger.debug("invoke_agent[%s]: gatekeeper passed", self.__class__.__name__)

        # --- Acquire lock with timeout ---
        await self.acquire(timeout)
        _logger.debug("invoke_agent[%s]: lock acquired", self.__class__.__name__)

        # --- Update output schema (serialized by lock) ---
        self._oap_current_output_schema = output_schema

        # --- Create or reuse runner (session + runner pair) ---
        session: Session | None = None
        runner: Runner | None = None
        if persistent_thread_id is not None:
            stored_uuid = self._oap_json["thread_store"].get(persistent_thread_id)
            if stored_uuid is not None:
                _logger.debug("invoke_agent[%s]: reusing thread %s", self.__class__.__name__, persistent_thread_id)
                session = self._oap_session_store.get(stored_uuid)
                if session is not None:
                    if session.is_active:
                        return Error(
                            f"Session {stored_uuid} is already active; "
                            "recursive invoke_agent on the same persistent thread is not allowed"
                        )
                    runner = self._oap_runner_store.get(persistent_thread_id)
                    if runner is None:
                        runner = await self._start_session(session)
        if session is None or runner is None:
            _logger.debug("invoke_agent[%s]: creating new session and runner", self.__class__.__name__)

            # Delegate all session creation to the dedicated method -- the
            # thread id names the thread when given, else it is anonymous.
            session = await self.create_thread(persistent_thread_id)
            runner = self._oap_runner_store[persistent_thread_id or str(session.uuid)]

        if persistent_thread_id is not None:
            if runner.state.get("_persistent_thread_id") is None:
                runner.state.create("_persistent_thread_id", persistent_thread_id)

        # Store user hooks on the session (clear first, then repopulate)
        # Local hooks are copied fresh from this invocation; transitive from the caller.
        if "local" in runner._hook_owner_order or "transitive" in runner._hook_owner_order:
            raise ValueError("Hooks already registered for this runner")
        runner._hook_owner_order.append("local")
        runner._hook_owner_order.append("transitive")
        for hook_point, hook_list in self._oap_local_hooks.items():
            runner.hooks["local", hook_point] = list(hook_list)
        if hooks is not None:
            for hook_point, hook_list in hooks.items():
                runner.hooks["transitive", hook_point] = list(hook_list)
        _logger.debug("invoke_agent[%s]: stored %d hooks on runner %s", self.__class__.__name__, len(runner.hooks.hook_points()), session.uuid)

        # Fire on_invoke hooks - first non-None string prevents invocation
        _invocation_prevented: str | None = None
        if hooks:
            ctx = {
                "role": self._oap_role.name,
                "prompt": prompt,
                "session": session,
            }
            for hook in hooks.get("on_invoke", []):
                result = hook(ctx)
                if result is not None:
                    _invocation_prevented = result
                    _logger.debug(
                        "invoke_agent[%s]: invocation prevented by hook: %s",
                        self.__class__.__name__, result,
                    )
                    break
        final_result: Any = None
        try:
            if _invocation_prevented is not None:
                return Error(_invocation_prevented)

            async def _on_step_done(r: Runner, status: ExecStatus) -> ExecStatus | None:
                produced = r.state.get("_oap_produced_data")
                errored = r.state.get("_oap_error")

                # Attempt to use assistant's text as structured output for non-tool-call LLMs.
                # LLMs that cannot use tool calls may still provide valid JSON as text.
                # We try to parse that text and inject it via _produce_output so the normal
                # FINISHED check below can pick it up and return it to the caller.
                if errored is None and produced is None:
                    if self._oap_current_output_schema is not None and self._oap_current_output_schema is not Any:
                        for msg in reversed(r.session.active_context.messages):
                            if msg.role == "assistant":
                                text_parts = [cp.text for cp in msg.content if cp.type == "text"]
                                if text_parts:
                                    text = "".join(text_parts)
                                    _logger.debug(
                                        "_on_step_done: attempting _produce_output with LLM text for non-tool-call LLM"
                                    )
                                    self._produce_output(text, runner=r)
                                    break

                if errored is not None:
                    _logger.debug("_on_step_done: error found, returning FINISHED")
                    return ExecStatus.FINISHED
                elif produced is not None:
                    _logger.debug("_on_step_done: produced answer found, returning FINISHED")
                    return ExecStatus.FINISHED
                elif status == ExecStatus.FINISHED:
                    attempts = r.state.get("_oap_output_attempts") + 1
                    r.state.force_set("_oap_output_attempts", attempts)
                    max_attempts = self._oap_role.max_output_attempts
                    if attempts >= max_attempts:
                        _logger.error(
                            "invoke_agent[%s]: max output attempts hit after %d reminder turns (limit=%d)",
                            self.__class__.__name__, attempts, max_attempts,
                        )
                        raise RuntimeError(
                            f"Agent exceeded max output attempts ({max_attempts}) by finishing steps without successfully calling `produce_output` or `produce_error`"
                        )

                    output_schema = self._oap_current_output_schema
                    desc = get_schema_description(output_schema)
                    json_schema, doc_entries = desc
                    schema_block = format_schema_for_prompt(json_schema, doc_entries)
                    reminder = (
                        f"It looks like you finished a step without calling `produce_output` or `produce_error`. "
                        f"If you have your final answer, call `produce_output` with arguments in the following schema:\n{schema_block} "
                    )

                    reminder_part = ContentPart.create_text(reminder)
                    reminder_part.origin = origin
                    await r.queue_message(Message.create(
                        role="user",
                        content_parts=[reminder_part],
                    ))
                return None

            if output_schema is not None and output_schema is not Any:
                runner.hooks["local", "after_step"].append(
                    lambda status: _on_step_done(runner, status)
                )
                _logger.debug(
                    "invoke_agent[%s]: after_step hook registered (strict schema)",
                    self.__class__.__name__,
                )

            content: list[ContentPart] = [ContentPart.create_text(prompt)]
            if image is not None:
                from peteos.conversation.media import create_media_content_part_async
                image_part = await create_media_content_part_async(image, timeout=timeout or 30.0)
                content.append(image_part)

            for part in content:
                part.origin = origin

            _logger.debug("invoke_agent[%s]: queuing prompt message", self.__class__.__name__)
            await runner.queue_message(Message.create(
                role="user",
                content_parts=content,
            ))

            reminder_msg = f"PRODUCE YOUR FINAL OUTPUT USING THE `produce_output` OR `produce_error` TOOL!\n" \
                           f"MIND THE OUTPUT SCHEMA!"
            start_time = time.time()

            iteration = 0
            runner.state.force_set("_oap_output_attempts", 0)
            final_result: Any = None
            while True:
                iteration += 1
                _logger.debug("invoke_agent[%s]: waiting for idle (iter %d)", self.__class__.__name__, iteration)
                await runner.wait_for_idle(timeout=timeout)
                _logger.debug("invoke_agent[%s]: idle reached (iter %d), checking state", self.__class__.__name__, iteration)

                # Check for critical error from step() - runner is in a fatal state, stop looping
                runner.take_critical_error()

                produced_data = runner.state.get("_oap_produced_data")
                if produced_data is not None:
                    _logger.debug("invoke_agent[%s]: produced_data found", self.__class__.__name__)
                    try:
                        final_result = relaxed_parse_data(produced_data, self._oap_current_output_schema)
                        return final_result
                    except ValueError as e:
                        _logger.warning("invoke_agent[%s]: produced answer failed to parse: %s", self.__class__.__name__, e)
                        final_result = Error(f"Agent produced answer that failed schema validation: {e}")
                    return final_result

                error_msg = runner.state.get("_oap_error")
                if error_msg is not None:
                    _logger.debug("invoke_agent[%s]: error found", self.__class__.__name__)
                    final_result = Error(error_msg)
                    return final_result

                max_turns = self._oap_role.max_output_turns
                if iteration > max_turns:
                    _logger.error(
                        "invoke_agent max_output_turns hit for %s thread=%s after %d turns (limit=%d)",
                        self.__class__.__name__,
                        persistent_thread_id,
                        iteration,
                        max_turns,
                    )
                    final_result = Error(f"Agent exceeded max output turns ({max_turns}) without producing output or error")
                    return final_result

                elapsed = time.time() - start_time
                if timeout is not None and elapsed > timeout:
                    _logger.error(
                        "invoke_agent timeout hit for %s thread=%s after %.1fs",
                        self.__class__.__name__,
                        persistent_thread_id,
                        elapsed,
                    )
                    raise TimeoutError(f"Agent did not produce output within {timeout}s timeout")

                if output_schema is None or output_schema is Any:
                    for msg in reversed(runner.session.active_context.messages):
                        if msg.role == "assistant":
                            text_parts = [cp.text for cp in msg.content if cp.type == "text"]
                            if text_parts:
                                text = "".join(text_parts)
                                if output_schema is Any:
                                    try:
                                        import json
                                        final_result = json.loads(text)
                                        _logger.debug(
                                            "invoke_agent[%s]: Any schema, parsed JSON (iter %d)",
                                            self.__class__.__name__,
                                            iteration,
                                        )
                                    except json.JSONDecodeError:
                                        final_result = text
                                        _logger.debug(
                                            "invoke_agent[%s]: Any schema, returning raw text (iter %d)",
                                            self.__class__.__name__,
                                            iteration,
                                        )
                                else:
                                    final_result = text
                                    _logger.debug(
                                        "invoke_agent[%s]: %s schema, returning text (iter %d)",
                                        self.__class__.__name__,
                                        output_schema,
                                        iteration,
                                    )
                                return final_result
                    if output_schema is None:
                        _logger.debug(
                            "invoke_agent[%s]: no output schema, no text, returning None (iter %d)",
                            self.__class__.__name__,
                            iteration,
                        )
                        return None
                    _logger.debug(
                        "invoke_agent[%s]: Any schema, no assistant text, queuing reminder (iter %d)",
                        self.__class__.__name__,
                        iteration,
                    )
                    waiting_part = ContentPart.create_text(
                        "I am still waiting for your final answer. Please provide your output."
                    )
                    waiting_part.origin = origin
                    await runner.queue_message(Message.create(
                        role="user",
                        content_parts=[waiting_part],
                    ))
                    continue

                _logger.debug("invoke_agent[%s]: queuing reminder (iter %d)", self.__class__.__name__, iteration)
                reminder_part = ContentPart.create_text(reminder_msg)
                reminder_part.origin = origin
                await runner.queue_message(Message.create(
                    role="user",
                    content_parts=[reminder_part],
                ))

        finally:
            # Fire on_invoke_complete hooks before cleanup
            if hooks and session is not None and final_result is not None:
                ctx = {
                    "role": self._oap_role.name,
                    "prompt": prompt,
                    "session": session,
                    "result": final_result,
                }
                for hook in hooks.get("on_invoke_complete", []):
                    hook(ctx)
                    _logger.debug("invoke_agent[%s]: fired on_invoke_complete hook", self.__class__.__name__)

            try:
                # Clean up temporary or anonymous threads immediately.
                if persistent_thread_id is None:
                    session_uuid_str = str(session.uuid)
                    await self.suspend_thread(session_uuid_str)
                    self._oap_runner_store.pop(session_uuid_str, None)
                    self._oap_session_store.pop(session_uuid_str, None)
                    self._oap_json["thread_store"].pop(session_uuid_str, None)
                    if session is not None:
                        session.save()

                # Park persistent threads for reuse without stopping the runner.
                else:
                    self._clear_oap_state(runner, session)

            except Exception as e:
                _logger.error(
                    "invoke_agent[%s]: error during suspend_thread: %s: %r",
                    self.__class__.__name__,
                    type(e).__name__,
                    e,
                )

            # Make sure to release the lock upon leaving 
            finally:
                await self.release()


    def _clear_oap_state(self, runner: Runner | None, session: Session | None) -> None:
        """Clear all invocation state so the next invoke_agent call starts fresh."""
        _logger.debug("invoke_agent[%s]: clearing OAP state", self.__class__.__name__)

        if runner is not None:
            # Remove produce_output data from the runner state.
            try:
                produced = runner.state.get("_oap_produced_data")
                if produced is not None:
                    runner.state.delete("_oap_produced_data")
            except KeyError:
                pass

            # Remove produce_error data from the runner state.
            try:
                error = runner.state.get("_oap_error")
                if error is not None:
                    runner.state.delete("_oap_error")
            except KeyError:
                pass

        if runner is not None:
            runner._hook_owners.pop("local", None)
            runner._hook_owners.pop("transitive", None)
            runner._hook_owner_order.remove("local")
            runner._hook_owner_order.remove("transitive")

        # Deactivate the session and save it for reuse on the next invocation.
        if session is not None:
            session.is_active = False
            if session._autosave:
                session.save()
            _logger.debug(
                "invoke_agent[%s]: cleared invocation state",
                self.__class__.__name__,
            )

    async def suspend_thread(self, thread_id: str) -> None:
        """Suspend a thread by thread_id: look up session and runner, clear state, stop runner."""
        _logger.debug("invoke_agent[%s]: suspending thread %s", self.__class__.__name__, thread_id)
        stored_uuid = self._oap_json["thread_store"].get(thread_id)
        if stored_uuid is None:
            return
        session = self._oap_session_store.get(stored_uuid)
        runner = self._oap_runner_store.get(thread_id)
        if runner is None and session is None:
            return

        # Clear OAP state and deactivate session for a clean teardown.
        self._clear_oap_state(runner, session)

        # Stop the runner with a 2-second timeout.
        if runner is not None:
            try:
                stop_task = await runner.stop(timeout=2.0)
                if stop_task:
                    await stop_task
            except Exception as e:
                _logger.error(
                    "AgenticObject[%s]: error during suspend_thread: %s: %r",
                    self.__class__.__name__,
                    type(e).__name__,
                    e,
                )

    async def attach_channel(self, channel: Channel, persistent_thread_id: str) -> None:
        """Attach a channel to the runner for a persistent thread.

        Args:
            channel: The channel to attach.
            persistent_thread_id: The ID of the persistent thread whose runner to attach to.

        Raises:
            KeyError: No runner found for the given persistent_thread_id.
        """
        runner = self._oap_runner_store.get(persistent_thread_id)
        if runner is None:
            raise KeyError(f"No runner found for persistent_thread_id: {persistent_thread_id}")
        await channel.attach(runner)

    async def notify_agent(
        self,
        prompt: str,
        persistent_thread_id: str,
        image: str | None = None,
        origin: str = "notify_agent",
    ) -> None:
        """Inject a user message directly into a running persistent thread.

        Does not invoke the agent for a response - only queues the message.
        The thread must already be running.

        Args:
            prompt: The text message to inject.
            persistent_thread_id: The ID of the persistent thread to target.
            image: Optional local file path or HTTP(S) URL to attach an image.
            origin: Optional origin string to stamp on each content part.

        Raises:
            KeyError: No runner found for the given persistent_thread_id.
        """
        # Check that a runner exists for this thread.
        if persistent_thread_id not in self._oap_runner_store:
            raise KeyError(f"No runner found for persistent_thread_id: {persistent_thread_id}")
        runner = self._oap_runner_store[persistent_thread_id]

        # Build the user message with optional image part.
        content: list[ContentPart] = [ContentPart.create_text(prompt)]
        if image is not None:
            from peteos.conversation.media import create_media_content_part_async
            image_part = await create_media_content_part_async(image, timeout=30.0)
            content.append(image_part)

        # Stamp each content part with the provided origin.
        for part in content:
            part.origin = origin

        # Inject the message into the runner's queue.
        await runner.queue_message(Message.create(role="user", content_parts=content))

    def __del__(self) -> None:
        """Stop all parked runners on object destruction."""
        # Stop each parked runner for every stored persistent thread.
        for thread_id, runner in self._oap_runner_store.items():
            try:
                # Skip if no event loop exists or one is already running - cannot safely stop from a GC context.
                try:
                    loop = asyncio.get_running_event_loop()
                    if loop.is_running():
                        continue
                except (AttributeError, RuntimeError):
                    continue

                # Stop the runner with a 2-second timeout.
                task = runner.stop(timeout=2.0)
                if task is not None:
                    loop.run_until_complete(task)
                _logger.debug(
                    "AgenticObject[%s]: stopped runner for thread %s",
                    self.__class__.__name__,
                    thread_id,
                )
            except Exception as e:
                _logger.error(
                    "AgenticObject[%s]: error stopping runner for thread %s: %s: %r",
                    self.__class__.__name__,
                    thread_id,
                    type(e).__name__,
                    e,
                )
