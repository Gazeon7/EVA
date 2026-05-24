from __future__ import annotations

import logging
from pathlib import Path
from typing import Any

import numpy as np

logger = logging.getLogger("eva.stt.voiceprint")


class VoiceprintEngine:
    """声纹验证引擎 — 基于 Sherpa-ONNX SpeakerEmbeddingExtractor。"""

    def __init__(
        self,
        model_path: str,
        voiceprint_path: str = "data/voiceprint.npy",
        threshold: float = 0.6,
    ) -> None:
        from sherpa_onnx import SpeakerEmbeddingExtractor, SpeakerEmbeddingExtractorConfig

        self._config = SpeakerEmbeddingExtractorConfig()
        self._config.model = model_path
        self._extractor = SpeakerEmbeddingExtractor(self._config)
        self._threshold = threshold
        self._vp_path = Path(voiceprint_path)
        self._embedding: np.ndarray | None = None

        if self._vp_path.exists():
            self._embedding = np.load(self._vp_path)
            logger.info(
                "Voiceprint loaded from %s (dim=%d)",
                self._vp_path,
                self._extractor.dim,
            )

    # ------------------------------------------------------------------
    # 公开 API
    # ------------------------------------------------------------------

    @property
    def is_enrolled(self) -> bool:
        return self._embedding is not None

    def enroll(self, pcm_data: bytes) -> None:
        """注册声纹：从 PCM 音频中提取 embedding 并存储。"""
        embedding = self._extract(pcm_data)
        self._vp_path.parent.mkdir(parents=True, exist_ok=True)
        np.save(self._vp_path, embedding)
        self._embedding = embedding
        logger.info("Voiceprint enrolled and saved to %s", self._vp_path)

    def verify(self, pcm_data: bytes) -> bool:
        """验证 PCM 音频是否属于已注册用户。"""
        if self._embedding is None:
            return True  # 未注册时不阻拦

        embedding = self._extract(pcm_data)
        score = float(np.dot(self._embedding, embedding))
        passed = score > self._threshold
        logger.debug("Voiceprint score=%.3f threshold=%.2f passed=%s", score, self._threshold, passed)
        return passed

    def verify_embedding(self, embedding: np.ndarray) -> tuple[bool, float]:
        """直接验证 embedding 向量。返回 (通过, 分数)。"""
        if self._embedding is None:
            return True, 1.0
        score = float(np.dot(self._embedding, embedding))
        return score > self._threshold, score

    def clear(self) -> None:
        self._embedding = None
        if self._vp_path.exists():
            self._vp_path.unlink()
        logger.info("Voiceprint cleared")

    def _extract(self, pcm_data: bytes) -> np.ndarray:
        """从 PCM 16kHz mono 16bit 提取说话人嵌入。"""
        samples = np.frombuffer(pcm_data, dtype=np.int16).astype(np.float32) / 32768.0
        stream = self._extractor.create_stream()
        stream.accept_waveform(sample_rate=16000, waveform=samples)
        if self._extractor.is_ready(stream):
            embedding = self._extractor.compute(stream)
            return embedding
        return np.zeros(self._extractor.dim, dtype=np.float32)
