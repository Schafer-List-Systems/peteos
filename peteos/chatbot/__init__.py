import asyncio

from peteos.chatbot.manager import ChatBotManager, BackendInfo
from peteos.chatbot.chatbot import ChatBot, ContextOverflowError
from peteos.chatbot.openaichatbot import OpenAIChatBot, OpenAIChatBotResponse
from peteos.chatbot.anthropicchatbot import AnthropicChatBot, AnthropicChatBotResponse
from peteos.chatbot.geminichatbot import GeminiChatBot, GeminiChatBotResponse
from peteos.chatbot.chatbotresponse import ChatBotResponse, GenericChatBotResponse
from peteos.chatbot.httpclient import HTTPClient
from peteos.chatbot.simplemock import SimpleMockChatBot, SimpleMockChatBotResponse, SimpleMockBackendProvider
from peteos.chatbot.response_types import StopReason, normalize_stop_reason
from peteos.conversation import ContentPart, Message, MessageRegistry, SystemPromptMessage, ToolDefinitionsMessage
from peteos.config import ConfigManager
from peteos.utils import get_logger, json

_logger = get_logger("peteos.chatbot")

# Bootstrap backends from peteos.json — runs after ConfigManager.init() has set CONFIG.
# The bootstrap is best-effort: it is skipped when CONFIG is unset (e.g. under
# test stubs that clear ConfigManager state) and when imported inside a running
# event loop (asyncio.run cannot be called there) — in that case the importing
# application must load backends itself via ChatBotManager.load_from_json().
try:
    _config_path = ConfigManager.resolve_path("{CONFIG}")
except KeyError:
    _logger.warning("[chatbot] CONFIG variable not set — skipping backend bootstrap")
    _config_path = None

if _config_path is not None and _config_path.exists():
    try:
        _running_loop = asyncio.get_running_loop()
    except RuntimeError:
        _running_loop = None
    if _running_loop is not None:
        _logger.warning(
            "[chatbot] imported inside a running event loop — skipping backend "
            "bootstrap; call ChatBotManager.load_from_json() from the loop"
        )
    else:
        with open(_config_path) as f:
            asyncio.run(ChatBotManager.load_from_json(json.load(f)))

__all__ = [
    "ChatBotManager", "BackendInfo",
    "ChatBot", "OpenAIChatBot", "AnthropicChatBot", "GeminiChatBot",
    "SimpleMockChatBot", "SimpleMockChatBotResponse", "SimpleMockBackendProvider",
    "OpenAIChatBotResponse",
    "ChatBotResponse", "GenericChatBotResponse", "AnthropicChatBotResponse", "GeminiChatBotResponse",
    "StopReason", "normalize_stop_reason",
    "ContentPart", "Message", "MessageRegistry", "SystemPromptMessage", "ToolDefinitionsMessage", "HTTPClient",
    "ContextOverflowError",
]