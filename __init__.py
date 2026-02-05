"""
MerchantAssist Bot - LLM-Powered Support Assistant
Helping small business owners with AI
"""

from .assistant import MerchantAssistant, AssistantResponse
from .llm import LLMClient, PromptTemplate
from .rag import KnowledgeBase, Document
from .intents import IntentClassifier, EntityExtractor
from .memory import ConversationMemory, SessionManager

__version__ = "1.0.0"
__all__ = [
    "MerchantAssistant",
    "AssistantResponse",
    "LLMClient",
    "PromptTemplate",
    "KnowledgeBase",
    "Document",
    "IntentClassifier",
    "EntityExtractor",
    "ConversationMemory",
    "SessionManager"
]
