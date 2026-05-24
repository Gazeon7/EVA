from __future__ import annotations

import asyncio
import logging
from collections.abc import AsyncIterator, Awaitable, Callable
from pathlib import Path

from server.brain.persona import PersonaLoader
from server.brain.postprocess import STTPostProcessor
from server.brain.provider import AdaptiveRouter, load_providers
from server.brain.store import ConversationStore

logger = logging.getLogger("eva.brain.engine")


class BrainEngine:
    """对话引擎：编排 persona + router + store + postprocess。"""

    def __init__(
        self,
        persona_path: Path,
        providers_path: str,
        corrections_path: Path,
        db_path: Path,
    ) -> None:
        self._persona = PersonaLoader(persona_path)
        self._router: AdaptiveRouter | None = None
        self._providers_path = providers_path
        self._store = ConversationStore(db_path)
        self._postprocess = STTPostProcessor(corrections_path)
        self._system_prompt: str = ""

    async def init(self) -> None:
        """加载人格、初始化 provider、建表。"""
        self._persona.load()
        self._system_prompt = self._persona.build_system_prompt()
        self._router = load_providers(self._providers_path)
        await self._store.init()
        logger.info("BrainEngine initialized")

    def postprocess_stt(self, text: str) -> str:
        """STT 字典纠正。"""
        return self._postprocess.process(text)

    async def chat_stream(
        self,
        user_text: str,
        send_chunk: Callable[[str], Awaitable[None]],
        send_done: Callable[[str], Awaitable[None]],
        llm_input: str | None = None,
    ) -> None:
        """流式对话：加载历史 → 调用 LLM → 回调前端 → 存储。"""
        if not self._router:
            logger.error("BrainEngine not initialized")
            return

        # 存用户真实输入，运行时增强上下文只给 LLM 看
        await self._store.save("user", user_text)

        # 加载历史
        history = await self._store.get_recent(20)
        messages = [
            {"role": role, "content": content} for role, content in history
        ]
        if llm_input is not None:
            messages[-1] = {"role": "user", "content": llm_input}

        # 选 provider
        provider = self._router.select()
        if not provider:
            logger.error("No healthy LLM provider available")
            await send_done("抱歉，当前没有可用的 AI 服务。")
            return

        logger.info("Using provider: %s", provider.name)

        # 流式调用（25 秒硬超时，防止挂起）
        full_reply = ""
        gen: AsyncIterator[str] | None = None
        reply_buf: list[str] = [""]

        async def _consume() -> None:
            nonlocal gen
            gen = provider.stream(messages, self._system_prompt)
            async for chunk in gen:
                reply_buf[0] += chunk
                await send_chunk(chunk)

        try:
            await asyncio.wait_for(_consume(), timeout=25)
            full_reply = reply_buf[0]
        except TimeoutError:
            logger.warning("LLM stream timed out after 25s")
            partial = reply_buf[0]
            full_reply = partial + "\n\n[回复超时，已截断]" if partial else "抱歉，AI 服务响应超时，请稍后再试。"
        except Exception:
            logger.exception("LLM stream failed")
            partial = reply_buf[0]
            full_reply = partial + "\n\n[回复中断]" if partial else "抱歉，AI 服务出现了问题。"
        finally:
            if gen is not None:
                try:
                    await gen.aclose()
                except Exception:
                    pass

        # 回调完成 + 存储
        await send_done(full_reply)
        if full_reply:
            await self._store.save("assistant", full_reply)
