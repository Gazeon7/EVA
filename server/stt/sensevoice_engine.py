from __future__ import annotations

import logging
from pathlib import Path

from server.stt.constants import SAMPLE_RATE

logger = logging.getLogger("eva.stt.engine")


class StreamingEngine:
    """Sherpa-ONNX 流式 STT 引擎（基于 Zipformer-Transducer 模型）。"""

    def __init__(self, model_dir: str, device: str = "cuda:0") -> None:
        from sherpa_onnx.online_recognizer import OnlineRecognizer

        model_path = Path(model_dir)
        use_cuda = "cuda" in device
        device_id = int(device.split(":")[1]) if ":" in device else 0

        self._recognizer = OnlineRecognizer.from_transducer(
            tokens=str(model_path / "tokens.txt"),
            encoder=str(model_path / "encoder-epoch-99-avg-1.onnx"),
            decoder=str(model_path / "decoder-epoch-99-avg-1.onnx"),
            joiner=str(model_path / "joiner-epoch-99-avg-1.onnx"),
            num_threads=2,
            sample_rate=SAMPLE_RATE,
            feature_dim=80,
            enable_endpoint_detection=True,
            rule1_min_trailing_silence=2.4,
            rule2_min_trailing_silence=1.2,
            rule3_min_utterance_length=300.0,
            decoding_method="greedy_search",
            max_active_paths=4,
            model_type="",
            modeling_unit="bpe",
            bpe_vocab=str(model_path / "bpe.vocab"),
            provider="cuda" if use_cuda else "cpu",
            device=device_id,
        )
        logger.info("Sherpa-ONNX streaming engine loaded from %s", model_dir)

    def create_stream(self):
        return self._recognizer.create_stream()

    def accept_waveform(self, stream, pcm_data: bytes) -> None:
        import numpy as np

        samples = np.frombuffer(pcm_data, dtype=np.int16).astype(np.float32) / 32768.0
        stream.accept_waveform(sample_rate=SAMPLE_RATE, waveform=samples)

    def is_ready(self, stream) -> bool:
        return self._recognizer.is_ready(stream)

    def decode(self, stream) -> None:
        self._recognizer.decode_stream(stream)

    def get_result(self, stream):
        return self._recognizer.get_result(stream)

    def is_endpoint(self, stream) -> bool:
        return self._recognizer.is_endpoint(stream)

    def reset(self, stream) -> None:
        self._recognizer.reset(stream)
