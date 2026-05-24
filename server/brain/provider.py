from __future__ import annotations

import json
import logging
import os
from abc import ABC, abstractmethod
from collections.abc import AsyncIterator
from dataclasses import dataclass, field

import httpx
import yaml

logger = logging.getLogger("eva.brain.provider")


@dataclass
class LLMProvider(ABC):
    """LLM Provider 抽象基类。"""

    name: str
    priority: int = 0
    healthy: bool = True

    @abstractmethod
    async def stream(
        self,
        messages: list[dict[str, str]],
        system: str,
        max_tokens: int = 2048,
        temperature: float = 0.5,
    ) -> AsyncIterator[str]:
        """流式生成，yield 文本片段。"""
        ...


@dataclass
class MiMoProvider(LLMProvider):
    """Anthropic Messages API 格式的 Provider。"""

    api_key: str = ""
    base_url: str = ""
    model: str = "mimo-v2-pro"
    max_tokens: int = 2048
    temperature: float = 0.5

    async def stream(
        self,
        messages: list[dict[str, str]],
        system: str,
        max_tokens: int = 2048,
        temperature: float = 0.5,
    ) -> AsyncIterator[str]:
        payload = {
            "model": self.model,
            "max_tokens": max_tokens,
            "temperature": temperature,
            "system": system,
            "messages": messages,
            "stream": True,
        }
        headers = {
            "x-api-key": self.api_key,
            "anthropic-version": "2023-06-01",
            "content-type": "application/json",
        }

        async with httpx.AsyncClient(timeout=httpx.Timeout(60, connect=10)) as client:
            async with client.stream(
                "POST",
                f"{self.base_url}/v1/messages",
                json=payload,
                headers=headers,
            ) as resp:
                resp.raise_for_status()
                async for line in resp.aiter_lines():
                    if not line.startswith("data: "):
                        continue
                    data = line[6:]
                    if data == "[DONE]":
                        break
                    try:
                        event = json.loads(data)
                    except json.JSONDecodeError:
                        continue
                    if event.get("type") == "content_block_delta":
                        text = event.get("delta", {}).get("text", "")
                        if text:
                            yield text

    def __post_init__(self) -> None:
        if not self.api_key or self.api_key == "your_key_here":
            self.healthy = False
            logger.warning("Provider %s: no API key, marking unhealthy", self.name)


@dataclass
class AdaptiveRouter:
    """按 priority 排序选择健康的 provider。"""

    providers: list[LLMProvider] = field(default_factory=list)

    def select(self) -> LLMProvider | None:
        for p in sorted(self.providers, key=lambda p: p.priority):
            if p.healthy:
                return p
        return None

    def mark_unhealthy(self, name: str) -> None:
        for p in self.providers:
            if p.name == name:
                p.healthy = False
                logger.warning("Provider %s marked unhealthy", name)
                break


def load_providers(path: str) -> AdaptiveRouter:
    """从 providers.yaml 加载 provider 配置。"""
    with open(path, encoding="utf-8") as f:
        data = yaml.safe_load(f) or {}

    providers: list[LLMProvider] = []
    for entry in data.get("providers", []):
        api_key = os.getenv(entry.get("api_key_env", ""), "")
        base_url = os.getenv(
            entry.get("base_url_env", ""),
            entry.get("base_url", ""),
        )
        provider = MiMoProvider(
            name=entry["name"],
            priority=entry.get("priority", 0),
            api_key=api_key,
            base_url=base_url,
            model=entry.get("model", "mimo-v2-pro"),
            max_tokens=entry.get("max_tokens", 2048),
            temperature=entry.get("temperature", 0.5),
        )
        providers.append(provider)
        logger.info(
            "Loaded provider: %s (priority=%d, healthy=%s)",
            provider.name,
            provider.priority,
            provider.healthy,
        )

    return AdaptiveRouter(providers=providers)
