"""
Base Agent class for the AI Author system.

Provides common functionality for all specialized agents including
LLM interaction, prompt management, and response handling.
"""

import asyncio
from abc import ABC, abstractmethod
from datetime import datetime
from typing import Optional, Any, AsyncGenerator
from pydantic import BaseModel, Field
import json

from ai_author.core.config import Config, get_config


class AgentResponse(BaseModel):
    """Structured response from an agent."""
    
    success: bool = True
    content: str = ""
    structured_data: Optional[dict] = None
    
    # Metadata
    agent_name: str = ""
    action: str = ""
    
    # Token usage
    tokens_used: int = 0
    prompt_tokens: int = 0
    completion_tokens: int = 0
    
    # Timing
    duration_seconds: float = 0.0
    timestamp: datetime = Field(default_factory=datetime.now)
    
    # Errors
    error: Optional[str] = None
    error_type: Optional[str] = None


class BaseAgent(ABC):
    """
    Base class for all AI Author agents.
    
    Handles:
    - LLM client initialization
    - Prompt construction
    - Response parsing
    - Error handling
    - Usage tracking
    """
    
    def __init__(
        self, 
        name: str,
        config: Optional[Config] = None,
        model_override: Optional[str] = None,
    ):
        self.name = name
        self.config = config or get_config()
        self.model = model_override or self.config.llm.model
        
        self._client = None
        self._total_tokens_used = 0
        self._total_calls = 0
        
        self._initialize_client()
    
    def _initialize_client(self):
        """Initialize the LLM client based on configuration."""
        provider = self.config.llm.provider
        self._init_error = None
        
        if provider == "openai":
            try:
                from openai import OpenAI, AsyncOpenAI
                api_key = self.config.llm.api_key
                if api_key:
                    self._client = AsyncOpenAI(api_key=api_key)
                    self._sync_client = OpenAI(api_key=api_key)
                else:
                    self._init_error = "OpenAI API key not set. Please set OPENAI_API_KEY in your .env file."
                    print(f"Warning: {self._init_error}")
            except ImportError:
                self._init_error = "OpenAI package not installed. Run: pip install openai"
                print(f"Warning: {self._init_error}")
        
        elif provider == "anthropic":
            try:
                from anthropic import Anthropic, AsyncAnthropic
                api_key = self.config.llm.anthropic_api_key
                if api_key:
                    self._client = AsyncAnthropic(api_key=api_key)
                else:
                    self._init_error = "Anthropic API key not set. Please set ANTHROPIC_API_KEY in your .env file."
                    print(f"Warning: {self._init_error}")
            except ImportError:
                self._init_error = "Anthropic package not installed. Run: pip install anthropic"
                print(f"Warning: {self._init_error}")
        else:
            self._init_error = f"Unknown LLM provider: {provider}. Supported: openai, anthropic"
            print(f"Warning: {self._init_error}")
    
    @abstractmethod
    def get_system_prompt(self) -> str:
        """Return the system prompt for this agent."""
        pass
    
    def build_prompt(
        self, 
        user_message: str, 
        context: Optional[str] = None,
        examples: Optional[list[dict]] = None,
    ) -> list[dict]:
        """Build the full prompt message list."""
        messages = [
            {"role": "system", "content": self.get_system_prompt()}
        ]
        
        # Add context if provided
        if context:
            messages.append({
                "role": "system", 
                "content": f"## Context\n{context}"
            })
        
        # Add examples if provided
        if examples:
            for example in examples:
                messages.append({
                    "role": "user", 
                    "content": example.get("user", "")
                })
                messages.append({
                    "role": "assistant", 
                    "content": example.get("assistant", "")
                })
        
        # Add the actual user message
        messages.append({"role": "user", "content": user_message})
        
        return messages
    
    async def generate(
        self,
        prompt: str,
        context: Optional[str] = None,
        temperature: Optional[float] = None,
        max_tokens: Optional[int] = None,
        json_mode: bool = False,
    ) -> AgentResponse:
        """
        Generate a response from the LLM.
        
        Args:
            prompt: The user prompt
            context: Optional context to include
            temperature: Override default temperature
            max_tokens: Override default max tokens
            json_mode: Whether to request JSON output
        
        Returns:
            AgentResponse with the generated content
        """
        start_time = datetime.now()
        
        if not self._client:
            error_msg = self._init_error if hasattr(self, '_init_error') and self._init_error else "LLM client not initialized"
            return AgentResponse(
                success=False,
                error=error_msg,
                error_type="client_error",
                agent_name=self.name,
            )
        
        messages = self.build_prompt(prompt, context)
        
        try:
            response = await self._call_llm(
                messages=messages,
                temperature=temperature or self.config.llm.temperature,
                max_tokens=max_tokens or self.config.llm.max_tokens,
                json_mode=json_mode,
            )
            
            duration = (datetime.now() - start_time).total_seconds()
            
            # Track usage
            self._total_tokens_used += response.tokens_used
            self._total_calls += 1
            
            response.agent_name = self.name
            response.duration_seconds = duration
            
            return response
            
        except Exception as e:
            return AgentResponse(
                success=False,
                error=str(e),
                error_type=type(e).__name__,
                agent_name=self.name,
                duration_seconds=(datetime.now() - start_time).total_seconds(),
            )
    
    async def _call_llm(
        self,
        messages: list[dict],
        temperature: float,
        max_tokens: int,
        json_mode: bool = False,
    ) -> AgentResponse:
        """Make the actual LLM API call."""
        provider = self.config.llm.provider
        
        if provider == "openai":
            kwargs = {
                "model": self.model,
                "messages": messages,
                "temperature": temperature,
                "max_tokens": max_tokens,
            }
            
            if json_mode:
                kwargs["response_format"] = {"type": "json_object"}
            
            response = await self._client.chat.completions.create(**kwargs)
            
            content = response.choices[0].message.content
            usage = response.usage
            
            return AgentResponse(
                success=True,
                content=content,
                tokens_used=usage.total_tokens if usage else 0,
                prompt_tokens=usage.prompt_tokens if usage else 0,
                completion_tokens=usage.completion_tokens if usage else 0,
            )
        
        elif provider == "anthropic":
            response = await self._client.messages.create(
                model=self.model,
                max_tokens=max_tokens,
                messages=[m for m in messages if m["role"] != "system"],
                system=messages[0]["content"] if messages else "",
            )
            
            content = response.content[0].text if response.content else ""
            
            return AgentResponse(
                success=True,
                content=content,
                tokens_used=response.usage.input_tokens + response.usage.output_tokens,
                prompt_tokens=response.usage.input_tokens,
                completion_tokens=response.usage.output_tokens,
            )
        
        else:
            raise ValueError(f"Unknown provider: {provider}")
    
    async def generate_structured(
        self,
        prompt: str,
        schema: dict[str, Any],
        context: Optional[str] = None,
    ) -> AgentResponse:
        """
        Generate structured output matching a schema.
        
        Uses JSON mode and instructs the model to follow the schema.
        """
        schema_prompt = f"""
{prompt}

Respond with a JSON object matching this schema:
```json
{json.dumps(schema, indent=2)}
```

Ensure your response is valid JSON.
"""
        
        response = await self.generate(
            prompt=schema_prompt,
            context=context,
            json_mode=True,
        )
        
        if response.success and response.content:
            try:
                # Parse and validate JSON
                parsed = json.loads(response.content)
                response.structured_data = parsed
            except json.JSONDecodeError as e:
                response.success = False
                response.error = f"Failed to parse JSON: {e}"
        
        return response
    
    async def generate_stream(
        self,
        prompt: str,
        context: Optional[str] = None,
    ) -> AsyncGenerator[str, None]:
        """Stream the response token by token."""
        if not self._client:
            yield "[Error: LLM client not initialized]"
            return
        
        messages = self.build_prompt(prompt, context)
        
        if self.config.llm.provider == "openai":
            stream = await self._client.chat.completions.create(
                model=self.model,
                messages=messages,
                temperature=self.config.llm.temperature,
                max_tokens=self.config.llm.max_tokens,
                stream=True,
            )
            
            async for chunk in stream:
                if chunk.choices[0].delta.content:
                    yield chunk.choices[0].delta.content
    
    def generate_sync(
        self,
        prompt: str,
        context: Optional[str] = None,
        temperature: Optional[float] = None,
        max_tokens: Optional[int] = None,
    ) -> AgentResponse:
        """Synchronous version of generate for simpler use cases."""
        return asyncio.run(self.generate(
            prompt=prompt,
            context=context,
            temperature=temperature,
            max_tokens=max_tokens,
        ))
    
    def get_usage_stats(self) -> dict:
        """Get usage statistics for this agent."""
        return {
            "agent_name": self.name,
            "total_tokens_used": self._total_tokens_used,
            "total_calls": self._total_calls,
            "average_tokens_per_call": (
                self._total_tokens_used / self._total_calls 
                if self._total_calls > 0 else 0
            ),
        }
    
    def reset_usage_stats(self):
        """Reset usage statistics."""
        self._total_tokens_used = 0
        self._total_calls = 0


class MockAgent(BaseAgent):
    """Mock agent for testing without LLM calls."""
    
    def __init__(self, name: str = "MockAgent", responses: Optional[list[str]] = None):
        self.name = name
        self.responses = responses or ["Mock response"]
        self._response_index = 0
        self._total_tokens_used = 0
        self._total_calls = 0
        self.config = get_config()
        self._client = True  # Fake client
    
    def get_system_prompt(self) -> str:
        return "You are a mock agent for testing."
    
    async def generate(
        self,
        prompt: str,
        context: Optional[str] = None,
        temperature: Optional[float] = None,
        max_tokens: Optional[int] = None,
        json_mode: bool = False,
    ) -> AgentResponse:
        response_text = self.responses[self._response_index % len(self.responses)]
        self._response_index += 1
        self._total_calls += 1
        
        return AgentResponse(
            success=True,
            content=response_text,
            agent_name=self.name,
            tokens_used=len(response_text.split()),
        )

