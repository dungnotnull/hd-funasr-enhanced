"""
Unified LLM Client — funasr-enhanced
Provider chain: Claude (primary) → OpenAI (fallback) → Ollama (offline).
Supports streaming and automatic retry with exponential backoff.
"""

import asyncio
import json
import logging
import os
import time
from typing import Any, AsyncIterator, Dict, List, Optional

logger = logging.getLogger("funasr.llm_client")

PROVIDER_PRIORITY = ["claude", "openai", "ollama"]

PROVIDER_MODELS = {
    "claude": "claude-opus-4-8",
    "openai": "gpt-4o",
    "ollama": "llama3",
}

MAX_RETRIES = 3
RETRY_BASE_DELAY = 1.0


class LLMClient:
    """
    Unified LLM client supporting Claude, OpenAI, and Ollama.
    Automatically falls back to the next provider on failure.
    """

    def __init__(self, config: Optional[Dict] = None) -> None:
        self.config = config or {}
        self._anthropic_client = None
        self._openai_client = None
        self._preferred_provider = self.config.get("provider", "claude")

    async def complete(
        self,
        prompt: str,
        max_tokens: int = 2048,
        temperature: float = 0.1,
        system: Optional[str] = None,
        provider: Optional[str] = None,
    ) -> str:
        """
        Complete a prompt using the provider chain.
        Returns the text response.
        """
        providers = self._get_provider_order(provider)

        for p in providers:
            try:
                logger.debug(f"Trying provider: {p}")
                response = await self._call_provider(p, prompt, max_tokens, temperature, system)
                if response:
                    logger.debug(f"Provider {p} responded ({len(response)} chars)")
                    return response
            except Exception as e:
                logger.warning(f"Provider {p} failed: {e}")

        raise RuntimeError("All LLM providers exhausted without a successful response")

    async def complete_with_retry(
        self,
        prompt: str,
        max_tokens: int = 2048,
        temperature: float = 0.1,
        provider: Optional[str] = None,
    ) -> str:
        """Complete with exponential backoff retry."""
        for attempt in range(MAX_RETRIES):
            try:
                return await self.complete(prompt, max_tokens, temperature, provider=provider)
            except Exception as e:
                if attempt == MAX_RETRIES - 1:
                    raise
                delay = RETRY_BASE_DELAY * (2 ** attempt)
                logger.warning(f"LLM call failed (attempt {attempt+1}/{MAX_RETRIES}); retrying in {delay}s: {e}")
                await asyncio.sleep(delay)

        raise RuntimeError("Max retries exceeded")

    async def stream_complete(
        self,
        prompt: str,
        max_tokens: int = 2048,
        temperature: float = 0.1,
        provider: Optional[str] = None,
    ) -> AsyncIterator[str]:
        """Stream completion tokens as they arrive."""
        providers = self._get_provider_order(provider)

        for p in providers:
            try:
                async for token in self._stream_provider(p, prompt, max_tokens, temperature):
                    yield token
                return
            except Exception as e:
                logger.warning(f"Streaming provider {p} failed: {e}")

    async def _call_provider(
        self,
        provider: str,
        prompt: str,
        max_tokens: int,
        temperature: float,
        system: Optional[str],
    ) -> str:
        if provider == "claude":
            return await self._call_claude(prompt, max_tokens, temperature, system)
        elif provider == "openai":
            return await self._call_openai(prompt, max_tokens, temperature, system)
        elif provider == "ollama":
            return await self._call_ollama(prompt, max_tokens, temperature)
        else:
            raise ValueError(f"Unknown provider: {provider}")

    async def _call_claude(
        self,
        prompt: str,
        max_tokens: int,
        temperature: float,
        system: Optional[str],
    ) -> str:
        api_key = os.environ.get("ANTHROPIC_API_KEY")
        if not api_key:
            raise EnvironmentError("ANTHROPIC_API_KEY not set")

        try:
            import anthropic

            if self._anthropic_client is None:
                self._anthropic_client = anthropic.AsyncAnthropic(api_key=api_key)

            messages = [{"role": "user", "content": prompt}]
            kwargs: Dict[str, Any] = {
                "model": self.config.get("claude_model", PROVIDER_MODELS["claude"]),
                "max_tokens": max_tokens,
                "temperature": temperature,
                "messages": messages,
            }
            if system:
                kwargs["system"] = system

            response = await self._anthropic_client.messages.create(**kwargs)
            return response.content[0].text

        except ImportError:
            raise ImportError("anthropic package not installed. Run: pip install anthropic")

    async def _call_openai(
        self,
        prompt: str,
        max_tokens: int,
        temperature: float,
        system: Optional[str],
    ) -> str:
        api_key = os.environ.get("OPENAI_API_KEY")
        if not api_key:
            raise EnvironmentError("OPENAI_API_KEY not set")

        try:
            from openai import AsyncOpenAI

            if self._openai_client is None:
                self._openai_client = AsyncOpenAI(api_key=api_key)

            messages = []
            if system:
                messages.append({"role": "system", "content": system})
            messages.append({"role": "user", "content": prompt})

            response = await self._openai_client.chat.completions.create(
                model=self.config.get("openai_model", PROVIDER_MODELS["openai"]),
                messages=messages,
                max_tokens=max_tokens,
                temperature=temperature,
            )
            return response.choices[0].message.content

        except ImportError:
            raise ImportError("openai package not installed. Run: pip install openai")

    async def _call_ollama(
        self,
        prompt: str,
        max_tokens: int,
        temperature: float,
    ) -> str:
        base_url = os.environ.get("OLLAMA_BASE_URL", "http://localhost:11434")

        try:
            import aiohttp

            payload = {
                "model": self.config.get("ollama_model", PROVIDER_MODELS["ollama"]),
                "prompt": prompt,
                "options": {"temperature": temperature, "num_predict": max_tokens},
                "stream": False,
            }

            async with aiohttp.ClientSession() as session:
                async with session.post(
                    f"{base_url}/api/generate",
                    json=payload,
                    timeout=aiohttp.ClientTimeout(total=120),
                ) as resp:
                    if resp.status != 200:
                        raise RuntimeError(f"Ollama returned HTTP {resp.status}")
                    data = await resp.json()
                    return data.get("response", "")

        except ImportError:
            raise ImportError("aiohttp not installed. Run: pip install aiohttp")

    async def _stream_provider(
        self,
        provider: str,
        prompt: str,
        max_tokens: int,
        temperature: float,
    ) -> AsyncIterator[str]:
        if provider == "claude":
            async for token in self._stream_claude(prompt, max_tokens, temperature):
                yield token
        elif provider == "openai":
            async for token in self._stream_openai(prompt, max_tokens, temperature):
                yield token
        elif provider == "ollama":
            async for token in self._stream_ollama(prompt, max_tokens, temperature):
                yield token

    async def _stream_claude(self, prompt: str, max_tokens: int, temperature: float) -> AsyncIterator[str]:
        api_key = os.environ.get("ANTHROPIC_API_KEY")
        if not api_key:
            raise EnvironmentError("ANTHROPIC_API_KEY not set")

        import anthropic
        if self._anthropic_client is None:
            self._anthropic_client = anthropic.AsyncAnthropic(api_key=api_key)

        async with self._anthropic_client.messages.stream(
            model=PROVIDER_MODELS["claude"],
            max_tokens=max_tokens,
            messages=[{"role": "user", "content": prompt}],
        ) as stream:
            async for text in stream.text_stream:
                yield text

    async def _stream_openai(self, prompt: str, max_tokens: int, temperature: float) -> AsyncIterator[str]:
        api_key = os.environ.get("OPENAI_API_KEY")
        if not api_key:
            raise EnvironmentError("OPENAI_API_KEY not set")

        from openai import AsyncOpenAI
        if self._openai_client is None:
            self._openai_client = AsyncOpenAI(api_key=api_key)

        stream = await self._openai_client.chat.completions.create(
            model=PROVIDER_MODELS["openai"],
            messages=[{"role": "user", "content": prompt}],
            max_tokens=max_tokens,
            temperature=temperature,
            stream=True,
        )
        async for chunk in stream:
            if chunk.choices[0].delta.content:
                yield chunk.choices[0].delta.content

    async def _stream_ollama(self, prompt: str, max_tokens: int, temperature: float) -> AsyncIterator[str]:
        base_url = os.environ.get("OLLAMA_BASE_URL", "http://localhost:11434")
        import aiohttp

        payload = {
            "model": PROVIDER_MODELS["ollama"],
            "prompt": prompt,
            "options": {"temperature": temperature, "num_predict": max_tokens},
            "stream": True,
        }
        async with aiohttp.ClientSession() as session:
            async with session.post(f"{base_url}/api/generate", json=payload) as resp:
                async for line in resp.content:
                    line = line.strip()
                    if line:
                        try:
                            data = json.loads(line)
                            if data.get("response"):
                                yield data["response"]
                        except json.JSONDecodeError:
                            pass

    def _get_provider_order(self, override: Optional[str] = None) -> List[str]:
        """Return provider list starting with the preferred/override provider."""
        if override and override in PROVIDER_PRIORITY:
            others = [p for p in PROVIDER_PRIORITY if p != override]
            return [override] + others
        preferred = self._preferred_provider or PROVIDER_PRIORITY[0]
        others = [p for p in PROVIDER_PRIORITY if p != preferred]
        return [preferred] + others

    def available_providers(self) -> Dict[str, bool]:
        """Check which providers have API keys configured."""
        return {
            "claude": bool(os.environ.get("ANTHROPIC_API_KEY")),
            "openai": bool(os.environ.get("OPENAI_API_KEY")),
            "ollama": True,  # Always available if running locally
        }
