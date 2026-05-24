from __future__ import annotations

import asyncio
import logging
from collections.abc import Awaitable, Callable

import torch

from server.stt.constants import CHUNK_SAMPLES, SAMPLE_RATE

logger = logging.getLogger("eva.stt.vad")

# VAD 概率阈值，高于此值认为是语音
SPEECH_THRESHOLD = 0.35


class VADetector:
    """Silero VAD 语音活动检测。"""

    def __init__(self, silence_threshold_ms: int = 800) -> None:
        self._silence_threshold_ms = silence_threshold_ms
        self._model: torch.nn.Module | None = None
        self._hidden = torch.zeros(2, 1, 64)
        self._sr = torch.tensor([SAMPLE_RATE])

        # 状态
        self._in_speech = False
        self._silence_frames = 0
        self._frames_per_threshold = silence_threshold_ms * SAMPLE_RATE // (1000 * CHUNK_SAMPLES)

    def _ensure_model(self) -> torch.nn.Module:
        if self._model is None:
            logger.info("Loading Silero VAD model (CPU)...")
            self._model, _ = torch.hub.load(
                repo_or_dir="snakers4/silero-vad",
                model="silero_vad",
                force_reload=False,
                onnx=False,
                trust_repo=True,
            )
            self._model.eval()
            logger.info("Silero VAD loaded")
        return self._model

    def load(self) -> None:
        """预加载模型。"""
        self._ensure_model()

    def is_speech(self, chunk: bytes) -> bool:
        """检测 30ms PCM 帧是否为语音。"""
        model = self._ensure_model()

        # bytes → float32 tensor [-1, 1]
        import struct

        samples = struct.unpack(f"<{len(chunk) // 2}h", chunk)
        audio = torch.tensor([s / 32768.0 for s in samples], dtype=torch.float32)

        with torch.no_grad():
            prob = model(audio, self._sr).item()

        return prob > SPEECH_THRESHOLD

    def feed(self, chunk: bytes) -> tuple[bool, bool]:
        """
        输入一帧 PCM，返回 (speech_started, silence_detected)。

        - speech_started: 从静音进入语音状态
        - silence_detected: 语音后静音超过阈值（一段语音结束）
        """
        is_speech = self.is_speech(chunk)
        speech_started = False
        silence_detected = False

        if is_speech:
            if not self._in_speech:
                speech_started = True
                logger.debug("Speech started")
            self._in_speech = True
            self._silence_frames = 0
        else:
            if self._in_speech:
                self._silence_frames += 1
                if self._silence_frames >= self._frames_per_threshold:
                    silence_detected = True
                    self._in_speech = False
                    self._silence_frames = 0
                    logger.debug("Silence detected (end of speech)")

        return speech_started, silence_detected

    def reset(self) -> None:
        self._in_speech = False
        self._silence_frames = 0
        self._hidden = torch.zeros(2, 1, 64)
