from __future__ import annotations

import asyncio
import logging
from collections.abc import Awaitable, Callable
from typing import Any

from server.core.events import bus
from server.eva_core.debug import DebugTimeline
from server.eva_core.segmenter import SpeechSegmenter
from server.eva_core.state import RuntimeState
from server.eva_core.turn import ActiveTurn, InterruptedTurn
from server.gateway.protocol import MsgType, WSMessage

logger = logging.getLogger("eva.core.runtime")

_SENTINEL = None

SendMessage = Callable[[WSMessage], Awaitable[None]]
SendBytes = Callable[[bytes], Awaitable[None]]


class VoiceRuntime:
    def __init__(
        self,
        *,
        send_message: SendMessage,
        send_bytes: SendBytes,
    ) -> None:
        self._send_message = send_message
        self._send_bytes = send_bytes
        self._brain: Any | None = None
        self._stt_pipeline: Any | None = None
        self._tts: Any | None = None
        self._voiceprint: object | None = None
        self._wake_word_engine: object | None = None

        self._state = RuntimeState.IDLE
        self._generation = 0
        self._stt_generation = 0
        self._stt_generation_at_recording = 0
        self._active_turn: ActiveTurn | None = None
        self._interrupted_turn: InterruptedTurn | None = None
        self._chat_task: asyncio.Task | None = None
        self._tts_task: asyncio.Task | None = None
        self._stt_decode_task: asyncio.Task | None = None
        self._tts_queue: asyncio.Queue[str | None] = asyncio.Queue()
        self._segmenter = SpeechSegmenter()
        self._debug = DebugTimeline()
        self._debug_event("runtime", "initialized")

    @property
    def state(self) -> RuntimeState:
        return self._state

    @property
    def debug_events(self) -> list[dict[str, Any]]:
        return self._debug.recent()

    def get_debug_events(self, n: int = 100) -> list[dict[str, Any]]:
        return self._debug.recent(n)

    def clear_debug_events(self) -> None:
        self._debug.clear()
        self._debug_event("runtime", "debug_cleared")

    def debug_snapshot(self) -> dict[str, Any]:
        vp_info = None
        if self._voiceprint and hasattr(self._voiceprint, "is_enrolled"):
            vp_info = {
                "enrolled": self._voiceprint.is_enrolled,
            }
        return {
            "state": self._state.value,
            "generation": self._generation,
            "stt_generation": self._stt_generation,
            "output_active": self.is_output_active(),
            "has_active_turn": self._active_turn is not None,
            "has_interrupted_turn": self._interrupted_turn is not None,
            "active_turn": self._turn_summary(self._active_turn),
            "interrupted_turn": self._interrupted_summary(),
            "tts_queue_size": self._tts_queue.qsize(),
            "voiceprint": vp_info,
        }

    @property
    def connected_features(self) -> list[str]:
        features = ["interrupt", "eva_core"]
        features.append("llm" if self._brain else "echo")
        if self._stt_pipeline:
            features.append("stt")
        if self._tts:
            features.append("tts")
        if self._voiceprint:
            features.append("voiceprint")
        if self._wake_word_engine:
            features.append("wake_word")
        return features

    def set_brain(self, brain: Any) -> None:
        self._brain = brain
        self._debug_event("dependency", "brain_attached")

    def set_stt_pipeline(self, pipeline: Any) -> None:
        self._stt_pipeline = pipeline
        pipeline.set_on_partial(self.handle_stt_partial)
        pipeline.set_on_final(self.handle_stt_final)
        pipeline.set_on_voiceprint_accept(self._on_voiceprint_accept)
        pipeline.set_on_voiceprint_reject(self._on_voiceprint_reject)
        self._debug_event("dependency", "stt_attached")

    def set_tts(self, tts: Any) -> None:
        self._tts = tts
        self._debug_event("dependency", "tts_attached")

    def set_voiceprint(self, vp: object) -> None:
        self._voiceprint = vp
        self._debug_event("dependency", "voiceprint_attached")

    def set_wake_word_engine(self, engine: object) -> None:
        self._wake_word_engine = engine
        self._debug_event("dependency", "wakeword_attached")

    def set_language(self, language: str) -> None:
        if self._stt_pipeline:
            self._stt_pipeline.set_language(language)
            self._debug_event("stt", "language_set", language=language or "auto")

    def feed_audio(self, data: bytes) -> None:
        if self._wake_word_engine and self._state in (RuntimeState.IDLE, RuntimeState.LISTENING):
            self._wake_word_engine.feed(data)
            if self._wake_word_engine.is_triggered:
                self._debug_event("wake_word", "detected")
                self._wake_word_engine.reset()
                asyncio.get_event_loop().create_task(self.handle_speech_start())

        if self._stt_pipeline:
            self._stt_pipeline.feed_audio(data)

    def is_output_active(self) -> bool:
        if self._chat_task and not self._chat_task.done():
            return True
        if self._tts_task and not self._tts_task.done():
            return True
        return False

    async def handle_text_input(self, text: str) -> None:
        self._debug_event("input", "text_received", text=text[:120], length=len(text))
        if self.is_output_active():
            await self.interrupt()

        await self._send_message(WSMessage(type=MsgType.USER_TEXT, data={"text": text}))
        await bus.emit("chat_received", text=text)

        if self._brain:
            await self._run_chat_stream(text)
            return

        reply = f"收到: {text}"
        await self._send_message(WSMessage(type=MsgType.DONE, data={"text": reply}))
        await bus.emit("turn_completed", user_input=text, response=reply)

    async def handle_speech_start(self) -> None:
        self._debug_event("stt", "speech_start")
        voiceprint_needed = self._voiceprint is not None and hasattr(self._voiceprint, "is_enrolled") and self._voiceprint.is_enrolled
        should_interrupt = self._state not in (RuntimeState.IDLE, RuntimeState.USER_SPEAKING) and self.is_output_active() and not voiceprint_needed
        if should_interrupt:
            await self.interrupt()
        self._transition(RuntimeState.USER_SPEAKING)
        if self._stt_pipeline:
            self._stt_generation_at_recording = self._stt_generation
            self._stt_pipeline.start_recording(self._stt_generation)
            if self._stt_decode_task and not self._stt_decode_task.done():
                self._stt_decode_task.cancel()
            self._stt_decode_task = asyncio.create_task(self._stt_pipeline.decode_loop())
            self._debug_event(
                "stt",
                "recording_started",
                stt_generation=self._stt_generation,
                voiceprint_pending=voiceprint_needed,
                should_interrupt=should_interrupt,
                current_state_before=self._state.value,
            )

    async def handle_speech_end(self) -> None:
        self._debug_event("stt", "speech_end")
        if self._stt_pipeline:
            await self._stt_pipeline.stop_recording()
        if self._state == RuntimeState.USER_SPEAKING:
            self._transition(RuntimeState.LISTENING)


    async def handle_stt_partial(self, text: str) -> None:
        if self._stt_generation != self._stt_generation_at_recording:
            return
        await self._send_message(WSMessage(type=MsgType.STT_PARTIAL, data={"text": text}))

    async def _on_voiceprint_accept(self) -> None:
        self._debug_event("voiceprint", "accepted")
        if self.is_output_active():
            await self.interrupt(keep_recording=True)
        self._stt_generation_at_recording = self._stt_generation
        await self._send_message(WSMessage(type=MsgType.VOICEPRINT_ACCEPT))

    async def _on_voiceprint_reject(self) -> None:
        self._debug_event("voiceprint", "rejected")
        await self._send_message(WSMessage(type=MsgType.VOICEPRINT_REJECT))

    async def handle_stt_final(self, text: str) -> None:
        text = text.strip()
        self._debug_event("stt", "final_received", text=text[:120], length=len(text))

        if self._stt_generation != self._stt_generation_at_recording:
            logger.debug("STT result after interrupt, skipping")
            self._debug_event("stt", "final_skipped", reason="interrupted_generation")
            return

        if not text:
            logger.debug("STT result empty, skipping")
            self._debug_event("stt", "final_skipped", reason="empty", text=text[:120])
            if self._state == RuntimeState.USER_SPEAKING:
                self._transition(RuntimeState.LISTENING)
            return

        if self._brain:
            text = self._brain.postprocess_stt(text)

        await self._send_message(WSMessage(type=MsgType.STT_FINAL, data={"text": text}))

        if self._stt_generation != self._stt_generation_at_recording:
            logger.debug("Interrupted before chat, skipping")
            self._debug_event("stt", "final_skipped", reason="interrupted_before_chat")
            return

        if self._brain:
            # 捕获当前 generation，防止并发 interrupt 导致 _run_chat_stream 用错值
            current_gen = self._generation
            await self._run_chat_stream(text, generation=current_gen)

    async def interrupt(self, *, keep_recording: bool = False) -> None:
        chat_active = self._chat_task is not None and not self._chat_task.done()
        tts_active = self._tts_task is not None and not self._tts_task.done()
        turn_active = self._active_turn is not None
        had_active_work = chat_active or tts_active or turn_active
        logger.info(
            "Interrupt check: chat_active=%s tts_active=%s turn_active=%s state=%s",
            chat_active, tts_active, turn_active, self._state.value,
        )
        self._generation += 1
        self._stt_generation += 1
        self._debug_event(
            "interrupt",
            "requested",
            had_active_work=had_active_work,
            new_generation=self._generation,
            new_stt_generation=self._stt_generation,
            keep_recording=keep_recording,
        )
        logger.info("Runtime generation advanced to %d", self._generation)

        if self._active_turn:
            self._active_turn.interrupted = True
            self._interrupted_turn = InterruptedTurn(
                original_user_text=self._active_turn.user_text,
                generated_text=self._active_turn.generated_text,
                spoken_text=self._active_turn.spoken_text,
                unspoken_text=self._active_turn.unspoken_text,
            )
            self._debug_event(
                "interrupt",
                "snapshot_created",
                generated_len=len(self._interrupted_turn.generated_text),
                spoken_len=len(self._interrupted_turn.spoken_text),
                unspoken_len=len(self._interrupted_turn.unspoken_text),
                original_user_text=self._interrupted_turn.original_user_text[:120],
            )
            logger.info(
                "Interrupted turn snapshotted: generated=%d spoken=%d unspoken=%d",
                len(self._interrupted_turn.generated_text),
                len(self._interrupted_turn.spoken_text),
                len(self._interrupted_turn.unspoken_text),
            )

        if self._chat_task and not self._chat_task.done():
            self._chat_task.cancel()

        self._drain_tts_queue()
        if self._tts_task and not self._tts_task.done():
            self._tts_task.cancel()

        self._segmenter.reset()
        if self._stt_pipeline and not keep_recording:
            self._stt_pipeline.reset()

        if self._stt_decode_task and not self._stt_decode_task.done():
            self._stt_decode_task.cancel()
        self._stt_decode_task = None

        self._active_turn = None
        self._transition(RuntimeState.INTERRUPTED if had_active_work else RuntimeState.LISTENING)
        await self._send_message(WSMessage(type=MsgType.INTERRUPTED))
        logger.info("Interrupted")

    async def _run_chat_stream(self, user_text: str, generation: int | None = None) -> None:
        generation = generation if generation is not None else self._generation
        llm_input = self._build_llm_input(user_text)
        self._debug_event(
            "llm",
            "turn_started",
            user_text=user_text[:120],
            augmented=llm_input != user_text,
        )
        self._active_turn = ActiveTurn(generation=generation, user_text=user_text)
        self._segmenter.reset()
        self._drain_tts_queue()
        self._transition(RuntimeState.THINKING)

        if self._tts:
            self._tts_task = asyncio.create_task(self._tts_loop(generation))

        async def send_chunk(chunk: str) -> None:
            if self._generation != generation or not self._active_turn:
                return
            self._active_turn.generated_text += chunk
            await self._send_message(WSMessage(type=MsgType.CHUNK, data={"text": chunk}))
            if self._tts:
                for segment in self._segmenter.add(chunk):
                    self._active_turn.queued_text += segment
                    self._tts_queue.put_nowait(segment)
                    self._debug_event(
                        "tts",
                        "segment_queued",
                        text=segment[:120],
                        length=len(segment),
                        queue_size=self._tts_queue.qsize(),
                    )
                    logger.info("Queued TTS segment: %s", segment[:30])
                    if self._state == RuntimeState.THINKING:
                        self._transition(RuntimeState.SPEAKING)

        async def send_done(full_text: str) -> None:
            if self._tts and self._generation == generation:
                remaining = self._segmenter.flush()
                if remaining:
                    if self._active_turn:
                        self._active_turn.queued_text += remaining
                    self._tts_queue.put_nowait(remaining)
                    self._debug_event(
                        "tts",
                        "segment_queued",
                        text=remaining[:120],
                        length=len(remaining),
                        queue_size=self._tts_queue.qsize(),
                        final=True,
                    )
                    logger.info("Queued final TTS segment: %s", remaining[:30])
                self._tts_queue.put_nowait(_SENTINEL)
            await self._send_message(WSMessage(type=MsgType.DONE, data={"text": full_text}))
            self._debug_event("llm", "turn_done", response_len=len(full_text))
            await bus.emit("turn_completed", user_input=user_text, response=full_text)
            if self._generation == generation and not self._tts:
                self._transition(RuntimeState.LISTENING)
                self._active_turn = None
                self._interrupted_turn = None

        self._chat_task = asyncio.current_task()
        try:
            await self._brain.chat_stream(user_text, send_chunk, send_done, llm_input=llm_input)
        except asyncio.CancelledError:
            pass
        finally:
            self._chat_task = None
            # TTS 已结束且同代 → 统一切状态
            if self._generation == generation and self._tts_task is None:
                self._transition(RuntimeState.LISTENING)
                self._active_turn = None
                self._interrupted_turn = None

    async def _tts_loop(self, generation: int) -> None:
        try:
            while self._generation == generation:
                segment = await self._tts_queue.get()
                if segment is _SENTINEL:
                    break
                if self._generation != generation:
                    break
                audio = await self._tts.synthesize(segment)
                if audio and self._generation == generation:
                    if self._active_turn:
                        self._active_turn.spoken_text += segment
                    await self._send_bytes(audio)
                    self._debug_event("tts", "audio_sent", text=segment[:120], length=len(segment), bytes=len(audio))
                    logger.info("Sent TTS audio segment: %s", segment[:30])
        except asyncio.CancelledError:
            pass
        finally:
            self._tts_task = None
            if self._generation == generation:
                # chat task 还活着时不切状态，让 _run_chat_stream 结束后统一处理
                chat_alive = self._chat_task is not None and not self._chat_task.done()
                if not chat_alive:
                    self._transition(RuntimeState.LISTENING)
                    self._active_turn = None
                    self._interrupted_turn = None

    def _build_llm_input(self, user_text: str) -> str:
        if not self._interrupted_turn:
            return user_text

        interrupted = self._interrupted_turn
        interrupted.new_user_text = user_text
        parts = [
            "你刚才正在回答用户的问题，但被用户打断了。",
            f"原始问题：{interrupted.original_user_text}",
        ]
        if interrupted.spoken_text:
            parts.append(f"你已经说出口或发送播放的内容：{interrupted.spoken_text}")
        if interrupted.unspoken_text:
            parts.append(f"你尚未说出口但准备表达的内容：{interrupted.unspoken_text}")
        parts.append(f"用户现在打断并补充：{user_text}")
        parts.append("请结合新信息继续，不要机械重复已经说过的内容。")
        return "\n".join(parts)

    def _drain_tts_queue(self) -> None:
        while not self._tts_queue.empty():
            try:
                self._tts_queue.get_nowait()
            except asyncio.QueueEmpty:
                break

    def _transition(self, state: RuntimeState) -> None:
        if self._state == state:
            return
        old_state = self._state
        logger.info("Runtime state: %s -> %s", old_state.value, state.value)
        self._state = state
        self._debug_event("state", "transition", old_state=old_state.value, new_state=state.value)

    def _debug_event(self, category: str, event: str, **details: Any) -> None:
        self._debug.record(
            category=category,
            event=event,
            state=self._state.value,
            generation=self._generation,
            **details,
        )

    def _turn_summary(self, turn: ActiveTurn | None) -> dict[str, Any] | None:
        if not turn:
            return None
        return {
            "generation": turn.generation,
            "user_text": turn.user_text,
            "generated_len": len(turn.generated_text),
            "spoken_len": len(turn.spoken_text),
            "queued_len": len(turn.queued_text),
            "unspoken_len": len(turn.unspoken_text),
            "interrupted": turn.interrupted,
        }

    def _interrupted_summary(self) -> dict[str, Any] | None:
        if not self._interrupted_turn:
            return None
        turn = self._interrupted_turn
        return {
            "original_user_text": turn.original_user_text,
            "generated_len": len(turn.generated_text),
            "spoken_len": len(turn.spoken_text),
            "unspoken_len": len(turn.unspoken_text),
            "new_user_text": turn.new_user_text,
        }
