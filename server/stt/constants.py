from __future__ import annotations

SAMPLE_RATE = 16000
CHANNELS = 1
SAMPLE_WIDTH = 2  # 16-bit PCM

CHUNK_SAMPLES = 512  # Silero VAD 最小要求 512 采样点
CHUNK_SIZE = CHUNK_SAMPLES * SAMPLE_WIDTH  # 1024 bytes
