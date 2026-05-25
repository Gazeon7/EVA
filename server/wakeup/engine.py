"""sherpa-onnx KeywordSpotter wrapper for EVA wake word detection."""

from __future__ import annotations

import logging
from pathlib import Path
from typing import Awaitable, Callable

import numpy as np

from server.wakeup.constants import EVA_TOKENS

logger = logging.getLogger("eva.wakeup")


class WakeWordEngine:
    """Sherpa-onnx KeywordSpotter for detecting EVA wake word."""

    def __init__(self, model_dir: str) -> None:
        from sherpa_onnx import KeywordSpotter

        model_path = Path(model_dir)
        keywords_file = model_path / "keywords_eva.txt"
        if not keywords_file.exists():
            keywords_file.write_text(
                f"{EVA_TOKENS} :1.0 #0.3 @eva\n", encoding="utf-8"
            )

        self._spotter = KeywordSpotter(
            tokens=str(model_path / "tokens.txt"),
            encoder=str(model_path / "encoder-epoch-99-avg-1.onnx"),
            decoder=str(model_path / "decoder-epoch-99-avg-1.onnx"),
            joiner=str(model_path / "joiner-epoch-99-avg-1.onnx"),
            keywords_file=str(keywords_file),
            num_threads=2,
            sample_rate=16000,
            feature_dim=80,
            max_active_paths=4,
            keywords_score=1.0,
            keywords_threshold=0.25,
            num_trailing_blanks=1,
            provider="cpu",
        )
        self._stream = self._spotter.create_stream()
        self._triggered = False
        self._on_detected: Callable[[], Awaitable[None]] | None = None
        logger.info("WakeWordEngine loaded from %s", model_dir)

    def set_on_detected(self, callback: Callable[[], Awaitable[None]]) -> None:
        self._on_detected = callback

    def feed(self, pcm: bytes) -> None:
        if self._triggered:
            return
        samples = np.frombuffer(pcm, dtype=np.int16).astype(np.float32) / 32768.0
        self._stream.accept_waveform(sample_rate=16000, waveform=samples)
        if self._spotter.is_ready(self._stream):
            self._spotter.decode_stream(self._stream)
            keyword = self._spotter.get_result(self._stream)
            if keyword:
                self._triggered = True
                logger.info("Wake word detected: %s", keyword)

    @property
    def is_triggered(self) -> bool:
        return self._triggered

    def reset(self) -> None:
        self._triggered = False
        self._stream = self._spotter.create_stream()
