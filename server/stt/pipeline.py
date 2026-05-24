from __future__ import annotations

import asyncio
import logging
from collections.abc import Awaitable, Callable

from server.stt.sensevoice_engine import StreamingEngine

logger = logging.getLogger("eva.stt.pipeline")


class STTPipeline:
    """流式 STT 管道 — Sherpa-ONNX 实时转写 + 声纹验证。"""

    def __init__(
        self,
        engine: StreamingEngine,
        voiceprint: object | None = None,  # VoiceprintEngine
        language: str = "",
    ) -> None:
        self._engine = engine
        self._voiceprint = voiceprint
        self._language = language

        # 回调
        self._on_partial: Callable[[str], Awaitable[None]] | None = None
        self._on_final: Callable[[str], Awaitable[None]] | None = None
        self._on_voiceprint_accept: Callable[[], Awaitable[None]] | None = None
        self._on_voiceprint_reject: Callable[[], Awaitable[None]] | None = None

        # 流状态
        self._stream: object | None = None
        self._buffer: bytearray = bytearray()
        self._recording = False
        self._generation = 0

        # 声纹状态
        self._voiceprint_passed = False
        self._voiceprint_check_done = False
        self._voiceprint_accumulator: bytearray = bytearray()
        self._VOICEPRINT_MIN_BYTES = 16000 * 2  # 500ms @ 16kHz 16bit

        # 增量转写
        self._last_partial = ""
        self._decode_interval = 0.15  # 150ms 解码一次

    # ------------------------------------------------------------------
    # 回调设置
    # ------------------------------------------------------------------

    def set_on_partial(self, callback: Callable[[str], Awaitable[None]]) -> None:
        self._on_partial = callback

    def set_on_final(self, callback: Callable[[str], Awaitable[None]]) -> None:
        self._on_final = callback

    def set_on_voiceprint_accept(self, callback: Callable[[], Awaitable[None]]) -> None:
        self._on_voiceprint_accept = callback

    def set_on_voiceprint_reject(self, callback: Callable[[], Awaitable[None]]) -> None:
        self._on_voiceprint_reject = callback

    def set_language(self, language: str) -> None:
        self._language = language

    # ------------------------------------------------------------------
    # 录音生命周期
    # ------------------------------------------------------------------

    def start_recording(self, generation: int) -> None:
        self._buffer.clear()
        self._stream = self._engine.create_stream()
        self._recording = True
        self._generation = generation
        self._last_partial = ""
        self._voiceprint_passed = not (self._voiceprint and self._voiceprint.is_enrolled)
        self._voiceprint_check_done = self._voiceprint_passed
        self._voiceprint_accumulator.clear()
        logger.info(
            "STT streaming started gen=%d voiceprint=%s",
            generation,
            "needed" if not self._voiceprint_check_done else "skip",
        )

    def feed_audio(self, data: bytes) -> None:
        if not self._recording or self._stream is None:
            return

        self._buffer.extend(data)

        # 送入流式引擎
        self._engine.accept_waveform(self._stream, data)

        # 声纹验证：累积音频
        if not self._voiceprint_check_done and self._voiceprint:
            self._voiceprint_accumulator.extend(data)
            if len(self._voiceprint_accumulator) >= self._VOICEPRINT_MIN_BYTES:
                import asyncio

                asyncio.create_task(self._run_voiceprint_check())

    async def _run_voiceprint_check(self) -> None:
        if self._voiceprint_check_done or self._voiceprint is None:
            return
        vp_data = bytes(self._voiceprint_accumulator)
        self._voiceprint_accumulator.clear()
        self._voiceprint_check_done = True

        try:
            self._voiceprint_passed = self._voiceprint.verify(vp_data)
            logger.info("Voiceprint check: %s", "passed" if self._voiceprint_passed else "rejected")
        except Exception:
            logger.exception("Voiceprint check failed")
            self._voiceprint_passed = True  # 出错时放行

        if self._voiceprint_passed and self._on_voiceprint_accept:
            await self._on_voiceprint_accept()
        elif not self._voiceprint_passed and self._on_voiceprint_reject:
            await self._on_voiceprint_reject()

    def _result_text(self, result: object) -> str:
        if result is None:
            return ""
        if isinstance(result, str):
            return result.strip()
        return (getattr(result, "text", "") or "").strip()

    async def decode_loop(self) -> None:
        """异步解码循环：定期检查 stream 是否有新结果。"""
        while self._recording and self._stream is not None:
            if self._engine.is_ready(self._stream):
                self._engine.decode(self._stream)

            text = self._result_text(self._engine.get_result(self._stream))

            if text and text != self._last_partial:
                new_part = text[len(self._last_partial):].strip()
                self._last_partial = text
                if new_part and self._voiceprint_passed and self._on_partial:
                    await self._on_partial(text)  # 发送累积文本；前端可增量显示
                    logger.debug("Partial: %s", text[:80])

            await asyncio.sleep(self._decode_interval)

    async def stop_recording(self) -> None:
        self._recording = False

        if self._stream is None:
            return

        # 最后解码
        while self._engine.is_ready(self._stream):
            self._engine.decode(self._stream)

        text = self._result_text(self._engine.get_result(self._stream))

        if not text:
            # 回退到批量转写：buffered PCM → faster-whisper
            if len(self._buffer) >= 16000 * 2 * 300 // 1000:  # > 300ms
                text = await self._fallback_transcribe()

        logger.info(
            "STT streaming stopped gen=%d voiceprint_ok=%s text_len=%d",
            self._generation,
            self._voiceprint_passed,
            len(text),
        )

        if self._voiceprint_passed and text and self._on_final:
            await self._on_final(text)
        elif not self._voiceprint_passed:
            logger.info("Voiceprint rejected — discarding utterance")

        self._stream = None

    async def _fallback_transcribe(self) -> str:
        """Sherpa 流式引擎无结果时回退到批量解码。"""
        try:
            import asyncio
            import numpy as np

            loop = asyncio.get_event_loop()

            def _decode_all() -> str:
                stream = self._engine.create_stream()
                samples = np.frombuffer(bytes(self._buffer), dtype=np.int16).astype(np.float32) / 32768.0
                stream.accept_waveform(sample_rate=16000, waveform=samples)
                self._engine._recognizer.decode_stream(stream)
                result = self._engine._recognizer.get_result(stream)
                return self._result_text(result)

            return await loop.run_in_executor(None, _decode_all)
        except Exception:
            logger.exception("Fallback transcription failed")
            return ""

    def reset(self) -> None:
        self._buffer.clear()
        self._recording = False
        self._stream = None
        self._last_partial = ""
        self._voiceprint_passed = False
        self._voiceprint_check_done = False
        self._voiceprint_accumulator.clear()
