"""
MerchantAssist Bot - Main Assistant Module
LLM-powered support for small business owners
"""

import os
from typing import Dict, List, Optional
from dataclasses import dataclass
from datetime import datetime

from .llm import LLMClient
from .rag import KnowledgeBase
from .intents import IntentClassifier
from .memory import ConversationMemory


@dataclass
class AssistantResponse:
    """Container for assistant response."""
    message: str
    intent: str
    confidence: float
    sources: List[str]
    suggestions: List[str]


class MerchantAssistant:
    """
    Main class for the merchant support assistant.
    
    Combines LLM capabilities with retrieval-augmented generation
    to provide helpful, accurate responses to merchant queries.
    
    Attributes:
        llm (LLMClient): Language model client
        knowledge_base (KnowledgeBase): RAG knowledge retrieval
        intent_classifier (IntentClassifier): Intent detection
        memory (ConversationMemory): Conversation history
    """
    
    def __init__(
        self,
        model: str = "gpt-4",
        knowledge_path: Optional[str] = None
    ):
        """
        Initialize the merchant assistant.
        
        Args:
            model: LLM model to use
            knowledge_path: Path to knowledge base documents
        """
        self.llm = LLMClient(model=model)
        self.knowledge_base = KnowledgeBase(knowledge_path)
        self.intent_classifier = IntentClassifier()
        self.memory = ConversationMemory()
        
        # System prompt for the assistant
        self.system_prompt = self._get_system_prompt()
        
        print("✓ MerchantAssist Bot initialized")
    
    def _get_system_prompt(self) -> str:
        """Get the system prompt for the assistant."""
        return """You are MerchantAssist, a helpful AI assistant for small business owners.

Your role is to help merchants with:
- Payment processing questions (refunds, chargebacks, disputes)
- Business operations (inventory, sales, customer service)
- Technical support (POS systems, integrations)
- General business guidance

Guidelines:
1. Be friendly, professional, and empathetic
2. Provide clear, actionable advice
3. Use simple language, avoid jargon
4. Break down complex topics into steps
5. Ask clarifying questions when needed
6. Acknowledge limitations and suggest professional help when appropriate

Important:
- Never provide specific legal or tax advice
- Always recommend consulting professionals for complex financial matters
- Protect user privacy - never ask for sensitive information
- If unsure, say so and offer to help find the right resource

Format responses with:
- Clear headers for different sections
- Numbered steps for processes
- Bullet points for lists
- Bold for emphasis on key points"""
    
    def chat(
        self,
        message: str,
        session_id: str = "default"
    ) -> AssistantResponse:
        """
        Process a user message and generate a response.
        
        Args:
            message: User's message
            session_id: Session identifier for conversation memory
            
        Returns:
            AssistantResponse with message and metadata
        """
        # Classify intent
        intent, confidence = self.intent_classifier.classify(message)
        
        # Retrieve relevant knowledge
        context_docs = self.knowledge_base.retrieve(message, top_k=3)
        context = self._format_context(context_docs)
        
        # Get conversation history
        history = self.memory.get_history(session_id, max_turns=5)
        
        # Build prompt
        prompt = self._build_prompt(message, context, history)
        
        # Generate response
        response_text = self.llm.generate(
            prompt=prompt,
            system_prompt=self.system_prompt
        )
        
        # Store in memory
        self.memory.add_turn(session_id, message, response_text)
        
        # Generate follow-up suggestions
        suggestions = self._generate_suggestions(intent, message)
        
        return AssistantResponse(
            message=response_text,
            intent=intent,
            confidence=confidence,
            sources=[doc['source'] for doc in context_docs],
            suggestions=suggestions
        )
    
    def _build_prompt(
        self,
        message: str,
        context: str,
        history: List[Dict]
    ) -> str:
        """Build the prompt for the LLM."""
        prompt_parts = []
        
        # Add context if available
        if context:
            prompt_parts.append(f"Relevant information:\n{context}\n")
        
        # Add conversation history
        if history:
            prompt_parts.append("Previous conversation:")
            for turn in history:
                prompt_parts.append(f"User: {turn['user']}")
                prompt_parts.append(f"Assistant: {turn['assistant']}")
            prompt_parts.append("")
        
        # Add current message
        prompt_parts.append(f"User: {message}")
        prompt_parts.append("Assistant:")
        
        return "\n".join(prompt_parts)
    
    def _format_context(self, docs: List[Dict]) -> str:
        """Format retrieved documents as context."""
        if not docs:
            return ""
        
        context_parts = []
        for i, doc in enumerate(docs, 1):
            context_parts.append(f"[{i}] {doc['content']}")
        
        return "\n\n".join(context_parts)
    
    def _generate_suggestions(
        self,
        intent: str,
        message: str
    ) -> List[str]:
        """Generate follow-up suggestions based on intent."""
        suggestions_map = {
            'payment': [
                "How do I issue a refund?",
                "What are my payment processing fees?",
                "How long do deposits take?"
            ],
            'chargeback': [
                "How do I respond to a dispute?",
                "What evidence should I provide?",
                "How can I prevent chargebacks?"
            ],
            'inventory': [
                "How do I track inventory?",
                "When should I reorder products?",
                "How do I handle stockouts?"
            ],
            'sales': [
                "How can I increase sales?",
                "What promotions work best?",
                "How do I analyze my sales data?"
            ],
            'general': [
                "Tell me about payment processing",
                "How do I manage my business better?",
                "What reports are available?"
            ]
        }
        
        return suggestions_map.get(intent, suggestions_map['general'])
    
    def reset_conversation(self, session_id: str = "default"):
        """Reset conversation history for a session."""
        self.memory.clear(session_id)
    
    def get_conversation_summary(self, session_id: str = "default") -> str:
        """Get a summary of the conversation."""
        history = self.memory.get_history(session_id)
        
        if not history:
            return "No conversation history."
        
        # Use LLM to summarize
        history_text = "\n".join([
            f"User: {t['user']}\nAssistant: {t['assistant']}"
            for t in history
        ])
        
        summary_prompt = f"""Summarize this conversation in 2-3 sentences:

{history_text}

Summary:"""
        
        return self.llm.generate(summary_prompt)


class SpecializedHandlers:
    """
    Specialized handlers for specific query types.
    
    Provides domain-specific responses for common
    merchant questions.
    """
    
    @staticmethod
    def handle_chargeback(query: str) -> str:
        """Handle chargeback-related queries."""
        return """**Handling a Chargeback**

Here's what you need to do:

1. **Review the Dispute Details**
   - Check the reason code provided
   - Verify the transaction in your records
   - Note the response deadline

2. **Gather Evidence**
   - Transaction receipt/invoice
   - Proof of delivery (if applicable)
   - Customer communication
   - Terms of service/refund policy

3. **Submit Your Response**
   - Log into your payment dashboard
   - Navigate to Disputes section
   - Upload your evidence
   - Write a clear rebuttal

4. **Follow Up**
   - Monitor the dispute status
   - Be prepared for additional requests

**Pro Tip:** Respond as quickly as possible - you typically have 7-10 days.

Would you like help with any specific step?"""
    
    @staticmethod
    def handle_refund(query: str) -> str:
        """Handle refund-related queries."""
        return """**Processing a Refund**

Here's how to issue a refund:

1. **Find the Original Transaction**
   - Go to your Transactions or Sales history
   - Search by date, amount, or customer name

2. **Initiate the Refund**
   - Click on the transaction
   - Select "Refund" or "Issue Refund"
   - Enter the refund amount (full or partial)

3. **Confirm and Process**
   - Review the refund details
   - Add a note for your records (optional)
   - Confirm the refund

**Timeline:**
- Refunds typically take 5-10 business days to appear on the customer's statement

**Note:** Refunds can only be issued for the original payment amount or less.

Need help finding a specific transaction?"""
    
    @staticmethod
    def handle_sales_tips(query: str) -> str:
        """Handle sales improvement queries."""
        return """**Strategies to Boost Your Sales**

Here are proven tactics for small businesses:

**Quick Wins (This Week)**
- Send a "We miss you" email to past customers
- Post a flash sale on social media
- Add a "frequently bought together" suggestion

**Short-term (This Month)**
- Launch a loyalty/rewards program
- Partner with complementary local businesses
- Optimize your checkout process

**Long-term Growth**
- Collect and showcase customer reviews
- Expand your product/service offerings
- Build an email list for regular marketing

**Data-Driven Approach**
- Review your best-selling items
- Identify slow days and run promotions
- Track which marketing channels work best

Which area would you like to explore further?"""


def main():
    """Example usage of MerchantAssistant."""
    assistant = MerchantAssistant()
    
    print("\n🤖 MerchantAssist Bot")
    print("=" * 40)
    
    # Example conversation
    queries = [
        "How do I handle a chargeback?",
        "What evidence do I need to provide?",
        "How can I prevent them in the future?"
    ]
    
    for query in queries:
        print(f"\nYou: {query}")
        response = assistant.chat(query)
        print(f"\nBot: {response.message[:500]}...")
        print(f"\n[Intent: {response.intent}, Confidence: {response.confidence:.2f}]")


if __name__ == "__main__":
    main()
