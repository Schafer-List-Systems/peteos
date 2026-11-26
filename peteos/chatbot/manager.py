"""ChatBot manager for multiple backend providers.

The manager owns the global backend registry that chatbot selection reads
from. Backends are the data — created, replaced and removed by
configuration. Providers are the code — the transport adapters a backend's
``api_type`` selects from; they are registered at runtime, never defined by
configuration.
"""

import asyncio
import os
import re
import socket
from dataclasses import dataclass
from typing import Any, Dict, List, Optional, Tuple

from watchdog.events import DirDeletedEvent, FileDeletedEvent

from .httpclient import HTTPClient
from .backendconfig import BackendConfig
from .chatbotconfig import ChatBotConfig
from .backendprovider import BackendProvider
from .openaiprovider import OpenAIChatBotProvider
from .anthropicprovider import AnthropicChatBotProvider
from .geminiprovider import GeminiChatBotProvider
from peteos.config import ConfigManager
from peteos.utils import get_logger, json
from peteos.utils.watchdog import Watchdog

_logger = get_logger(__name__)


@dataclass
class BackendInfo:
    """Information about a backend provider."""
    name: str
    url: str
    api_type: str  # "openai", "anthropic", or "gemini"
    models: Dict[str, Any]  # model_id -> ChatBot instance


class ChatBotManager:
    """Manager for multiple LLM backend providers.

    Uses class-level state so backends are globally accessible without
    passing an instance around. API-specific model listing and chatbot
    creation are delegated to BackendProvider instances.
    """

    # The backend registry is the manager's single piece of mutable data —
    # every selection reads it, reloads replace it wholesale.
    _backends: Dict[str, BackendInfo] = {}
    _timeout: Optional[float] = None

    # The provider registry is the extensibility point: api_type strings map
    # to adapter instances, and new transports register here instead of
    # extending hard-coded lists. Backend configs only ever reference these
    # adapters by name — the configuration selects, the code implements.
    _providers: Dict[str, BackendProvider] = {
        "openai": OpenAIChatBotProvider(),
        "anthropic": AnthropicChatBotProvider(),
        "gemini": GeminiChatBotProvider(),
    }

    # Auto-reload state — installed by enable_auto_reload(), removed by
    # disable_auto_reload(). All of it lives on the class because the
    # registry it guards lives on the class.
    _watchdog: Optional[Watchdog] = None
    _config_filename: Optional[str] = None
    _config_path: Optional[Any] = None
    _pending_reload: Optional[asyncio.Task] = None
    _reload_lock: Optional[asyncio.Lock] = None
    _reload_debounce: float = 0.5

    def __init__(self, timeout: Optional[float] = None) -> None:
        """Update the default timeout for backward compatibility.

        Args:
            timeout: HTTP request timeout in seconds. Pass None for no timeout.
        """
        if timeout is not None:
            # The timeout is class-level so every later HTTPClient picks it up.
            ChatBotManager._timeout = timeout
            BackendConfig._default_timeout = timeout

    @classmethod
    def reset(cls) -> None:
        """Clear all backends.

        Use in tests or when reloading configuration. Does not remove
        registered providers — use ``unregister_provider`` for that.
        """
        cls._backends.clear()

    @classmethod
    async def add_backend(
        cls,
        name: str,
        url: Optional[str] = None,
        api_type: Optional[str] = None,
        **kwargs
    ) -> BackendInfo:
        """Add a new backend and auto-detect its capabilities.

        Args:
            name: Unique identifier for the backend.
            url: Base URL of the API (e.g., "http://localhost:8000").
                 Optional for mock providers.
            api_type: Optional API type override ("openai", "anthropic", "gemini",
                      or any registered provider type like "simple-mock").
                     If not provided, API type is auto-detected (requires url).
            **kwargs: Configuration options (streaming, max_tokens, api_key, etc.).

        Returns:
            BackendInfo with detected API type and discovered models.

        Raises:
            ValueError: If backend with same name already exists.
            RuntimeError: If API detection fails.
        """
        # The name is the registry key — a duplicate would silently shadow
        # the existing backend's chatbots.
        if name in cls._backends:
            raise ValueError(f"Backend '{name}' already exists")

        config = BackendConfig.from_dict({
            "name": name,
            "url": url,
            **{"api_type": api_type},
            **kwargs,
        })
        return await cls._add_backend(config)

    @classmethod
    async def _build_backend(cls, config: BackendConfig) -> BackendInfo:
        """Build a complete BackendInfo without touching class-level state.

        Detection failure, unknown api_type, or provider errors propagate —
        the caller decides what a failed build means for the registry.

        Args:
            config: The backend configuration to build from.

        Returns:
            A BackendInfo with one ChatBot per discovered model.
        """
        # One HTTP client per backend — all of the backend's chatbots share it.
        client = HTTPClient(
            timeout=config.timeout,
            retry_delays=config.retry_delays,
        )

        # Resolve the adapter: an explicit api_type must exist in the provider
        # registry, while a missing one is auto-detected by probing the
        # registered providers in turn.
        if config.api_type is None:
            config.api_type, models = await cls._detect_api_and_list_models(config.url, config.api_key)
        else:
            provider = cls._providers.get(config.api_type)
            if provider is None:
                raise RuntimeError(f"No provider registered for api_type: {config.api_type}")
            models = await provider.list_models(config.url, config.api_key)

        # One ChatBot per discovered model, each stamped with its priority
        # from the backend's model_priorities — selection later sorts by it.
        provider = cls._providers[config.api_type]
        chatbots: Dict[str, Any] = {}
        for model_id in models:
            chatbot_config = ChatBotConfig.from_dict({
                **vars(config),
                "model": model_id,
                "priority": (config.model_priorities or {}).get(model_id, 0),
            })
            chatbots[model_id] = provider.create_chatbot(client, chatbot_config)

        return BackendInfo(
            name=config.name,
            url=config.url,
            api_type=config.api_type,
            models=chatbots,
        )

    @classmethod
    async def _add_backend(cls, config: BackendConfig) -> BackendInfo:
        """Add a backend from a BackendConfig."""
        # The duplicate check guards the class-level registry — the build
        # itself never touches class state, so a failure leaves nothing behind.
        if config.name in cls._backends:
            raise ValueError(f"Duplicate backend name '{config.name}' in configuration")

        # Build completely, then commit in one step.
        info = await cls._build_backend(config)
        cls._backends[config.name] = info
        return info

    @classmethod
    def remove_backend(cls, name: str) -> bool:
        """Remove a backend and all its ChatBot instances.

        Runners holding references to the old chatbots keep theirs — only
        new selections see the removal.

        Args:
            name: Backend identifier.

        Returns:
            True if backend was removed, False if not found.
        """
        if name in cls._backends:
            del cls._backends[name]
            return True
        return False

    @classmethod
    def register_provider(cls, api_type: str, provider: "BackendProvider") -> None:
        """Register a new backend provider.

        A registered api_type becomes valid in every backend configuration —
        reloads validate against this registry, never against a hard-coded
        list of transports.

        Args:
            api_type: Unique API type identifier (e.g. "simple-mock").
            provider: BackendProvider instance to handle chatbot creation.

        Raises:
            ValueError: If provider with same api_type already exists.
        """
        if api_type in cls._providers:
            raise ValueError(f"Provider already registered for api_type: {api_type}")
        cls._providers[api_type] = provider

    @classmethod
    def unregister_provider(cls, api_type: str) -> bool:
        """Remove a backend provider.

        Args:
            api_type: API type identifier of the provider to remove.

        Returns:
            True if provider was removed, False if not found.
        """
        if api_type in cls._providers:
            del cls._providers[api_type]
            return True
        return False

    @staticmethod
    def _classify_exception(exc: Exception) -> bool:
        """Return True if the exception is soft (should try next provider).

        Fatal errors are re-raised immediately; the backend is genuinely
        unavailable so other providers won't help either.

        Args:
            exc: The caught exception.

        Returns:
            True for soft errors (try next provider), False for fatal errors.
        """
        import httpx

        # Fatal: network/transport-level issues
        if isinstance(exc, (httpx.RequestError, httpx.InvalidURL,
                            socket.error, ConnectionRefusedError, OSError)):
            return False

        # Fatal: timeouts
        if isinstance(exc, httpx.TimeoutException):
            return False

        # Soft: got an HTTP response but not right for this provider
        if isinstance(exc, (httpx.HTTPStatusError, httpx.ProtocolError,
                            httpx.RemoteProtocolError)):
            return True

        # Soft: malformed response (wrong JSON shape, missing fields, etc.)
        if isinstance(exc, (ValueError, KeyError, TypeError,
                            json.JSONDecodeError)):
            return True

        # Unknown: re-raise conservatively
        return False

    @staticmethod
    async def _detect_api_and_list_models(
        url: str, api_key: Optional[str] = None
    ) -> Tuple[str, List[str]]:
        """Detect API type by probing all providers and listing available models.

        Classifies each exception as fatal (re-raise immediately — the backend
        is unreachable) or soft (collect and try the next provider). If all
        providers yield soft errors, raises a RuntimeError with diagnostics
        for all of them.

        Probing order: OpenAI -> Anthropic -> Gemini (backward compat).

        Args:
            url: Base URL to probe.
            api_key: Optional API key for authentication.

        Returns:
            Tuple of (api_type, [model_ids]).

        Raises:
            RuntimeError: If no provider succeeds and all errors were soft.
            (Fatal exceptions propagate immediately.)
        """
        soft_errors: list[str] = []

        # Probe the built-in transports in turn — the first provider that
        # lists models wins, so the probing order is also the preference order.
        for api_type, provider_name in [
            ("openai", "OpenAI"),
            ("anthropic", "Anthropic"),
            ("gemini", "Gemini"),
        ]:
            try:
                models = await ChatBotManager._providers[api_type].list_models(
                    url, api_key
                )
                if models:
                    return api_type, models
                soft_errors.append(f"{provider_name}: no models found")
            except Exception as exc:
                # Soft errors fall through to the next provider; fatal ones
                # mean the backend is unreachable and probing is over.
                if ChatBotManager._classify_exception(exc):
                    soft_errors.append(
                        f"{provider_name}: {type(exc).__name__}: {exc}"
                    )
                else:
                    raise

        raise RuntimeError(
            f"Failed to detect API type or list models from {url}.\n"
            f"Providers tried:\n"
            + "\n".join(f"  - {e}" for e in soft_errors)
        )

    @classmethod
    def list_available(cls) -> List[Tuple[str, Any]]:
        """List every available model across all backends.

        The offer chatbot selection draws from — unfiltered and unordered.
        Ranking is the caller's concern.

        Returns:
            List of (model_id, ChatBot) tuples.
        """
        offer: List[Tuple[str, Any]] = []
        for backend in cls._backends.values():
            for model_id, chatbot in backend.models.items():
                offer.append((model_id, chatbot))
        return offer

    @classmethod
    def list_chatbots(cls, model_regex: str) -> List[Tuple[str, Any]]:
        """List all ChatBot instances matching a regex pattern.

        Args:
            model_regex: Regex pattern to match model IDs.

        Returns:
            List of (model_id, ChatBot) tuples, sorted by descending priority
            (higher priority first), then alphabetically by model_id for ties.
        """
        pattern = re.compile(model_regex)
        results = []

        # The pattern matches anywhere in the model id — search, not fullmatch.
        for backend in cls._backends.values():
            for model_id, chatbot in backend.models.items():
                if pattern.search(model_id):
                    results.append((model_id, chatbot))

        # Highest priority first; ties broken alphabetically by model id.
        return sorted(results, key=lambda x: (-x[1].priority, x[0]))

    @classmethod
    async def load_from_json(cls, json_obj: dict) -> None:
        """Load backend configuration from JSON object.

        Clears current state and recreates all backends from the JSON.
        API types can be auto-detected or explicitly specified in config.

        This is the cold-start path — it clears before building. Use
        ``reload_from_json`` for live reloads; it swaps atomically instead.

        Config format:
            {
                "backends": [
                    {
                        "name": "my-backend",
                        "url": "http://localhost:8000",
                        "api_type": "anthropic",
                        "streaming": false
                    }
                ]
            }

        Args:
            json_obj: Dict with "backends" key containing list of backend configs.
        """
        cls._backends.clear()

        for backend_config in json_obj.get("backends", []):
            config = BackendConfig.from_dict(backend_config)

            # Same rule as reload_from_json: the api_type must resolve in the
            # provider registry — registered providers are the extensibility
            # point, hard-coded transports are not.
            if config.api_type is not None and config.api_type not in cls._providers:
                raise ValueError(f"Invalid api_type in config: {config.api_type}")

            await cls._add_backend(config)

    @classmethod
    async def load_from_file(cls, filepath: str) -> None:
        """Load backend configuration from JSON file.

        Args:
            filepath: Path to JSON configuration file.
        """
        with open(filepath, "r") as f:
            json_obj = json.load(f)
        await cls.load_from_json(json_obj)

    @classmethod
    async def reload_from_json(cls, json_obj: dict) -> None:
        """Replace all backends atomically from a parsed configuration object.

        The complete new registry is built into a local dict first; class
        state is only touched by one final assignment, so concurrent
        selections always see either the old or the new registry — never a
        partial one. Any failure (invalid api_type, duplicate name,
        unreachable backend) aborts the reload and leaves the old registry
        serving.

        Args:
            json_obj: Dict with a "backends" key containing backend configs.

        Raises:
            ValueError: On invalid api_type or duplicate backend names.
            RuntimeError: If a backend cannot be built.
        """
        # Build the complete new registry offline — a failure anywhere in
        # this loop aborts before any class state is touched.
        new_backends: Dict[str, BackendInfo] = {}
        for backend_config in json_obj.get("backends", []):
            config = BackendConfig.from_dict(backend_config)

            # The api_type must resolve in the provider registry — never
            # hard-code the built-in transports here; registered providers
            # are the extensibility point.
            if config.api_type is not None and config.api_type not in cls._providers:
                raise ValueError(f"Invalid api_type in config: {config.api_type}")
            if config.name in new_backends:
                raise ValueError(f"Duplicate backend name '{config.name}' in configuration")

            new_backends[config.name] = await cls._build_backend(config)

        # Single atomic assignment — the swap is indivisible because no
        # await separates the old registry from the new one.
        cls._backends = new_backends
        _logger.info("[chatbot] backend registry reloaded — %d backend(s)", len(new_backends))

    @classmethod
    async def enable_auto_reload(cls) -> bool:
        """Watch the config file and refill the registry whenever it changes.

        Watches the config file's parent directory (so save-style changes are
        seen regardless of how the editor writes the file) and reloads the
        registry from the file after changes have settled. Must be awaited
        from the application's event loop; the callback fires in that loop.

        Returns:
            True if the watchdog was installed, False when it is already
            active or the config path is unavailable (no peteos.json).
        """
        # One watchdog per manager — a second enable would stack watches.
        if cls._watchdog is not None:
            _logger.debug("[chatbot] auto-reload already enabled")
            return False

        # The config path comes from the ConfigManager — without it there is
        # nothing to watch (e.g. under test stubs or a missing peteos.json).
        try:
            config_path = ConfigManager.resolve_path("{CONFIG}")
        except KeyError:
            _logger.warning("[chatbot] CONFIG variable not set — auto-reload not enabled")
            return False

        # Watch the parent directory, not the file itself: editors that save
        # by replacing the file swap its inode, which silently detaches an
        # inode-attached watch. The callback filters for the config filename.
        cls._watchdog = Watchdog(name="ChatBotManager")
        cls._config_filename = config_path.name
        cls._config_path = config_path
        cls._reload_lock = asyncio.Lock()
        await cls._watchdog.watch(
            "peteos.json",
            config_path.parent,
            lambda event: cls._on_config_event(event),
        )
        _logger.info("[chatbot] auto-reload watching %s", config_path)
        return True

    @classmethod
    def disable_auto_reload(cls) -> None:
        """Remove the config watcher and cancel any pending reload."""
        # Stopping the watchdog also discards its registrations.
        if cls._watchdog is not None:
            cls._watchdog.stop()
            cls._watchdog = None

        # A pending reload is obsolete — the next enable schedules fresh ones.
        if cls._pending_reload is not None:
            cls._pending_reload.cancel()
            cls._pending_reload = None

        cls._config_filename = None
        cls._config_path = None
        cls._reload_lock = None

    @classmethod
    def _on_config_event(cls, event: Any) -> None:
        """React to a filesystem event on the config file.

        Runs on the registering loop's thread via call_soon_threadsafe.
        Ignores events for other files and deletions — the contract is that
        the config file always exists; every other change schedules a
        debounced reload.

        Args:
            event: The watchdog FileSystemEvent.
        """
        # The watch covers the whole directory — only the config file itself
        # counts, sibling files are noise.
        src_path = getattr(event, "src_path", None)
        if not isinstance(src_path, str) or os.path.basename(src_path) != cls._config_filename:
            return

        # Deletions are ignored — the file always exists by contract, and a
        # disappearing config must never empty the registry.
        if isinstance(event, (FileDeletedEvent, DirDeletedEvent)):
            return

        # Debounce: each event resets the timer — one save, one reload.
        if cls._pending_reload is not None:
            cls._pending_reload.cancel()
        cls._pending_reload = asyncio.ensure_future(cls._debounced_reload())

    @classmethod
    async def _debounced_reload(cls) -> None:
        """Reload the registry from disk after changes have settled."""
        try:
            # Let the event storm pass — the last event schedules this reload.
            await asyncio.sleep(cls._reload_debounce)

            # Serialize with any in-flight reload — reading and swapping in
            # one section means the registry converges to the file on disk.
            if cls._reload_lock is None:
                cls._reload_lock = asyncio.Lock()
            async with cls._reload_lock:
                await cls._reload_from_file(cls._config_path)
        except asyncio.CancelledError:
            raise
        except Exception as e:
            # Every failure keeps the current registry serving — the next
            # file change retries.
            _logger.warning(
                "[chatbot] config reload skipped — %s: %s (keeping current backends)",
                type(e).__name__, e,
            )

    @classmethod
    async def _reload_from_file(cls, config_path: Any) -> None:
        """Parse the config file and reload the registry, never raising.

        A parse error or a failed backend build logs and keeps the current
        registry serving; the next file change retries.

        Args:
            config_path: Path to the configuration file.
        """
        # Parse first — a truncated or malformed file aborts before the
        # registry is touched; reload_from_json's build-then-swap covers
        # backend-level failures the same way.
        with open(config_path) as f:
            json_obj = json.load(f)
        await cls.reload_from_json(json_obj)
