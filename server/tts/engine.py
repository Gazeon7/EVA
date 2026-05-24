from __future__ import annotations

import asyncio
import logging

import edge_tts

logger = logging.getLogger("eva.tts.engine")


class TTSEngine:
    """edge-tts 封装，按句合成 MP3。"""

    def __init__(
        self,
        voice: str = "zh-CN-XiaoxiaoNeural",
        rate: str = "+0%",
        volume: str = "+0%",
    ) -> None:
        self._voice = voice
        self._rate = rate
        self._volume = volume

    async def synthesize(self, text: str, timeout: float = 10.0) -> bytes | None:
        """合成单句，返回 MP3 字节，失败返回 None。"""
        text = text.strip()
        if not text:
            return None
        try:
            communicate = edge_tts.Communicate(
                text, self._voice, rate=self._rate, volume=self._volume
            )
            chunks: list[bytes] = []
            async with asyncio.timeout(timeout):
                async for chunk in communicate.stream():
                    if chunk["type"] == "audio":
                        chunks.append(chunk["data"])
            if chunks:
                return b"".join(chunks)
            return None
        except Exception:
            logger.exception("TTS synthesis failed for: %s", text[:30])
            return None
