"""Tests for ChatBotManager.reload_from_json and the config auto-reload."""

import asyncio
import json
from pathlib import Path
from unittest.mock import AsyncMock, MagicMock, patch

import pytest

from peteos.chatbot.manager import ChatBotManager
from peteos.chatbot.backendprovider import BackendProvider
from peteos.chatbot.chatbot import ChatBot
from peteos.chatbot.chatbotconfig import ChatBotConfig
from peteos.chatbot.simplemock import SimpleMockBackendProvider, SimpleMockChatBot
from peteos.config import ConfigManager
from watchdog.events import FileDeletedEvent


def _config_entry(name: str) -> dict:
    """Create a minimal mock-provider backend config entry."""
    return {"name": name, "api_type": "mock", "url": f"mock://{name}"}


@pytest.fixture(autouse=True)
def _mock_provider_and_state():
    """Register the mock provider and snapshot/restore all class-level state."""
    snapshot = (
        dict(ChatBotManager._backends),
        dict(ChatBotManager._providers),
        dict(ConfigManager._variables),
        ChatBotManager._watchdog,
        ChatBotManager._config_filename,
        ChatBotManager._config_path,
        ChatBotManager._pending_reload,
        ChatBotManager._reload_lock,
    )
    # Registered after the snapshot - teardown removes anything the test added.
    ChatBotManager.register_provider("mock", SimpleMockBackendProvider([]))
    yield
    # Cancel a pending debounced reload before restoring the old references.
    if (
        ChatBotManager._pending_reload is not None
        and not ChatBotManager._pending_reload.done()
    ):
        ChatBotManager._pending_reload.cancel()
    if ChatBotManager._watchdog is not None:
        ChatBotManager._watchdog.stop()
    ChatBotManager._backends.clear()
    ChatBotManager._backends.update(snapshot[0])
    for name in list(ChatBotManager._providers):
        if name not in snapshot[1]:
            ChatBotManager.unregister_provider(name)
    for name, value in snapshot[1].items():
        ChatBotManager._providers.setdefault(name, value)
    ConfigManager._variables.clear()
    ConfigManager._variables.update(snapshot[2])
    (
        ChatBotManager._watchdog,
        ChatBotManager._config_filename,
        ChatBotManager._config_path,
        ChatBotManager._pending_reload,
        ChatBotManager._reload_lock,
    ) = snapshot[3:]


class TestReloadFromJson:
    """Tests for the atomic build-then-swap registry refill."""

    async def test_reload_swaps_registry(self):
        await ChatBotManager.reload_from_json({"backends": [_config_entry("b1")]})

        assert set(ChatBotManager._backends) == {"b1"}
        info = ChatBotManager._backends["b1"]
        assert info.api_type == "mock"
        assert "simple-mock" in info.models

    async def test_reload_replaces_previous_backends(self):
        await ChatBotManager.reload_from_json({"backends": [_config_entry("b1")]})
        await ChatBotManager.reload_from_json({"backends": [_config_entry("b2")]})

        assert set(ChatBotManager._backends) == {"b2"}

    async def test_reload_applies_model_priorities(self):
        # The mock provider ignores configs, so the wiring is verified with
        # a provider that captures the ChatBotConfig it receives.
        captured: dict = {}

        class _CapturingProvider(BackendProvider):
            async def list_models(self, url: str, api_key: str | None = None) -> list:
                return ["simple-mock"]

            def create_chatbot(self, http_client, config: ChatBotConfig) -> ChatBot:
                captured[config.model] = config
                return SimpleMockChatBot([])

        ChatBotManager.register_provider("capturing", _CapturingProvider())
        await ChatBotManager.reload_from_json({"backends": [
            {**_config_entry("b1"), "api_type": "capturing",
             "model_priorities": {"simple-mock": 7}},
        ]})

        assert captured["simple-mock"].priority == 7

    async def test_reload_failure_keeps_old_registry(self):
        await ChatBotManager.reload_from_json({"backends": [_config_entry("b1")]})
        old = ChatBotManager._backends["b1"]

        # Unknown api_type fails the build - the old registry must survive.
        with pytest.raises(ValueError):
            await ChatBotManager.reload_from_json({"backends": [
                {"name": "b2", "api_type": "does-not-exist", "url": "mock://"},
            ]})

        assert ChatBotManager._backends["b1"] is old

    async def test_reload_duplicate_name_keeps_old_registry(self):
        await ChatBotManager.reload_from_json({"backends": [_config_entry("b1")]})

        # The duplicate is detected mid-build - the swap never happens.
        with pytest.raises(ValueError):
            await ChatBotManager.reload_from_json({
                "backends": [_config_entry("b2"), _config_entry("b2")],
            })

        assert set(ChatBotManager._backends) == {"b1"}

    async def test_load_from_json_accepts_registered_providers(self):
        """The cold-start path validates against the registry, not a hard-coded list."""
        await ChatBotManager.load_from_json({"backends": [_config_entry("b1")]})

        assert set(ChatBotManager._backends) == {"b1"}
        assert ChatBotManager._backends["b1"].api_type == "mock"

    async def test_list_available_returns_all_models(self):
        """The offer spans every backend's models, unfiltered and unordered."""
        await ChatBotManager.reload_from_json({"backends": [
            _config_entry("b1"), _config_entry("b2"),
        ]})

        offer = ChatBotManager.list_available()
        assert len(offer) == 2
        registry_chatbots = [
            chatbot
            for name in ("b1", "b2")
            for chatbot in ChatBotManager._backends[name].models.values()
        ]
        assert {id(chatbot) for _, chatbot in offer} == {id(chatbot) for chatbot in registry_chatbots}


class TestAutoReload:
    """Tests for the watchdog-driven config reload."""

    async def test_enable_is_idempotent(self, tmp_path):
        config = tmp_path / "peteos.json"
        config.write_text(json.dumps({"backends": []}))
        ConfigManager._variables["CONFIG"] = str(config)

        assert await ChatBotManager.enable_auto_reload() is True
        assert await ChatBotManager.enable_auto_reload() is False

        ChatBotManager.disable_auto_reload()

    async def test_file_change_triggers_reload(self, tmp_path):
        config = tmp_path / "peteos.json"
        config.write_text(json.dumps({"backends": [_config_entry("before")]}))
        ConfigManager._variables["CONFIG"] = str(config)

        assert await ChatBotManager.enable_auto_reload() is True

        config.write_text(json.dumps({"backends": [_config_entry("after")]}))
        await asyncio.sleep(1.5)  # debounce 0.5s + margin for event delivery

        assert set(ChatBotManager._backends) == {"after"}
        ChatBotManager.disable_auto_reload()

    async def test_disable_stops_reloading(self, tmp_path):
        config = tmp_path / "peteos.json"
        config.write_text(json.dumps({"backends": [_config_entry("prime")]}))
        ConfigManager._variables["CONFIG"] = str(config)
        await ChatBotManager.enable_auto_reload()

        # Prime the registry with one change - enable only watches.
        config.write_text(json.dumps({"backends": [_config_entry("loaded")]}))
        await asyncio.sleep(1.5)
        assert set(ChatBotManager._backends) == {"loaded"}

        # After disabling, further changes must not reload.
        ChatBotManager.disable_auto_reload()
        config.write_text(json.dumps({"backends": [_config_entry("after")]}))
        await asyncio.sleep(1.5)

        assert set(ChatBotManager._backends) == {"loaded"}

    async def test_debounce_coalesces_event_storms(self):
        ChatBotManager._config_filename = "peteos.json"
        ChatBotManager._config_path = Path("/nonexistent/peteos.json")
        spy = AsyncMock()

        with patch.object(ChatBotManager, "_reload_from_file", spy):
            for _ in range(3):
                ChatBotManager._on_config_event(MagicMock(src_path="/x/peteos.json"))
            await asyncio.sleep(1.0)

        assert spy.await_count == 1

    async def test_event_filter_ignores_other_files_and_deletions(self):
        ChatBotManager._config_filename = "peteos.json"

        # Other files and deletions must not schedule a reload.
        ChatBotManager._on_config_event(MagicMock(src_path="/x/other.json"))
        ChatBotManager._on_config_event(FileDeletedEvent("/x/peteos.json"))
        assert ChatBotManager._pending_reload is None

        # A matching modification does schedule one.
        ChatBotManager._on_config_event(MagicMock(src_path="/x/peteos.json"))
        assert ChatBotManager._pending_reload is not None
        ChatBotManager._pending_reload.cancel()

    async def test_invalid_json_keeps_old_registry(self, tmp_path):
        config = tmp_path / "peteos.json"
        config.write_text(json.dumps({"backends": [_config_entry("b1")]}))
        ConfigManager._variables["CONFIG"] = str(config)
        await ChatBotManager.enable_auto_reload()

        # Prime the registry with one change - enable only watches.
        config.write_text(json.dumps({"backends": [_config_entry("b2")]}))
        await asyncio.sleep(1.5)
        assert set(ChatBotManager._backends) == {"b2"}

        # An invalid file is skipped - the last good registry keeps serving.
        config.write_text("{not valid json")
        await asyncio.sleep(1.5)

        assert set(ChatBotManager._backends) == {"b2"}
        ChatBotManager.disable_auto_reload()
