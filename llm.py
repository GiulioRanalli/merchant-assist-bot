"""
LLM Client Module
Wrapper for OpenAI and other LLM providers
"""

import os
from typing import Dict, List, Optional
from dataclasses import dataclass


@dataclass
class LLMConfig:
    """Configuration for LLM client."""
    model: str = "gpt-4"
    temperature: float = 0.7
    max_tokens: int = 1000
    top_p: float = 1.0


class LLMClient:
    """
    Client for interacting with Large Language Models.
    
    Provides a unified interface for different LLM providers
    with support for conversation history and streaming.
    """
    
    def __init__(
        self,
        model: str = "gpt-4",
        api_key: Optional[str] = None
    ):
        """
        Initialize the LLM client.
        
        Args:
            model: Model name to use
            api_key: API key (defaults to environment variable)
        """
        self.model = model
        self.api_key = api_key or os.getenv("OPENAI_API_KEY")
        self.config = LLMConfig(model=model)
        
        # Initialize OpenAI client
        self._init_client()
    
    def _init_client(self):
        """Initialize the OpenAI client."""
        try:
            from openai import OpenAI
            self.client = OpenAI(api_key=self.api_key)
            self.is_available = True
        except ImportError:
            print("Warning: OpenAI package not installed. Using mock responses.")
            self.client = None
            self.is_available = False
        except Exception as e:
            print(f"Warning: Could not initialize OpenAI client: {e}")
            self.client = None
            self.is_available = False
    
    def generate(
        self,
        prompt: str,
        system_prompt: Optional[str] = None,
        temperature: Optional[float] = None,
        max_tokens: Optional[int] = None
    ) -> str:
        """
        Generate a response from the LLM.
        
        Args:
            prompt: User prompt
            system_prompt: System instructions
            temperature: Sampling temperature
            max_tokens: Maximum response tokens
            
        Returns:
            Generated response text
        """
        if not self.is_available:
            return self._mock_response(prompt)
        
        messages = []
        
        if system_prompt:
            messages.append({
                "role": "system",
                "content": system_prompt
            })
        
        messages.append({
            "role": "user",
            "content": prompt
        })
        
        try:
            response = self.client.chat.completions.create(
                model=self.model,
                messages=messages,
                temperature=temperature or self.config.temperature,
                max_tokens=max_tokens or self.config.max_tokens,
                top_p=self.config.top_p
            )
            
            return response.choices[0].message.content
            
        except Exception as e:
            print(f"Error generating response: {e}")
            return self._mock_response(prompt)
    
    def generate_with_history(
        self,
        prompt: str,
        history: List[Dict],
        system_prompt: Optional[str] = None
    ) -> str:
        """
        Generate response with conversation history.
        
        Args:
            prompt: Current user prompt
            history: List of previous turns
            system_prompt: System instructions
            
        Returns:
            Generated response text
        """
        if not self.is_available:
            return self._mock_response(prompt)
        
        messages = []
        
        if system_prompt:
            messages.append({
                "role": "system",
                "content": system_prompt
            })
        
        # Add history
        for turn in history:
            messages.append({
                "role": "user",
                "content": turn.get("user", "")
            })
            messages.append({
                "role": "assistant",
                "content": turn.get("assistant", "")
            })
        
        # Add current prompt
        messages.append({
            "role": "user",
            "content": prompt
        })
        
        try:
            response = self.client.chat.completions.create(
                model=self.model,
                messages=messages,
                temperature=self.config.temperature,
                max_tokens=self.config.max_tokens
            )
            
            return response.choices[0].message.content
            
        except Exception as e:
            print(f"Error generating response: {e}")
            return self._mock_response(prompt)
    
    def _mock_response(self, prompt: str) -> str:
        """Generate a mock response when API is unavailable."""
        prompt_lower = prompt.lower()
        
        if "chargeback" in prompt_lower:
            return """To handle a chargeback:

1. Review the dispute details in your dashboard
2. Gather evidence (receipts, delivery proof, communications)
3. Submit your response within the deadline
4. Monitor the outcome

Would you like more specific guidance?"""
        
        elif "refund" in prompt_lower:
            return """To process a refund:

1. Find the original transaction
2. Click "Refund" and enter the amount
3. Confirm the refund

Refunds typically take 5-10 business days to process.

Need help with anything else?"""
        
        elif "sales" in prompt_lower:
            return """Here are some ways to boost sales:

- Run limited-time promotions
- Engage with customers on social media
- Offer loyalty rewards
- Optimize your checkout process

Which strategy interests you most?"""
        
        else:
            return """I'm here to help with your business questions!

I can assist with:
- Payment processing
- Chargebacks and disputes
- Refunds
- Sales strategies
- Inventory management

What would you like to know?"""
    
    def count_tokens(self, text: str) -> int:
        """
        Estimate token count for text.
        
        Args:
            text: Text to count tokens for
            
        Returns:
            Estimated token count
        """
        # Simple estimation: ~4 characters per token
        return len(text) // 4
    
    def set_config(
        self,
        temperature: Optional[float] = None,
        max_tokens: Optional[int] = None,
        top_p: Optional[float] = None
    ):
        """Update LLM configuration."""
        if temperature is not None:
            self.config.temperature = temperature
        if max_tokens is not None:
            self.config.max_tokens = max_tokens
        if top_p is not None:
            self.config.top_p = top_p


class PromptTemplate:
    """
    Template for constructing prompts.
    
    Provides reusable prompt templates with variable substitution.
    """
    
    def __init__(self, template: str):
        """
        Initialize prompt template.
        
        Args:
            template: Template string with {variable} placeholders
        """
        self.template = template
    
    def format(self, **kwargs) -> str:
        """
        Format template with provided variables.
        
        Args:
            **kwargs: Variable values to substitute
            
        Returns:
            Formatted prompt string
        """
        return self.template.format(**kwargs)
    
    @classmethod
    def merchant_support(cls) -> 'PromptTemplate':
        """Get merchant support prompt template."""
        return cls("""You are helping a small business owner with their question.

Context from knowledge base:
{context}

Customer question: {question}

Provide a helpful, clear response. If you're not sure about something, say so.
Use bullet points and numbered steps where appropriate.""")
    
    @classmethod
    def summarize_conversation(cls) -> 'PromptTemplate':
        """Get conversation summary prompt template."""
        return cls("""Summarize this customer support conversation in 2-3 sentences.
Focus on the main issue and resolution.

Conversation:
{conversation}

Summary:""")
