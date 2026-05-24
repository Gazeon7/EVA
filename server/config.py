from __future__ import annotations

import os
from pathlib import Path

from dotenv import load_dotenv

# 项目根目录
ROOT_DIR = Path(__file__).resolve().parent.parent

# 加载 .env
load_dotenv(ROOT_DIR / ".env")


class Config:
    """全局配置，启动时校验。"""

    # --- LLM ---
    MIMO_API_KEY: str = os.getenv("MIMO_API_KEY", "")
    MIMO_BASE_URL: str = os.getenv(
        "MIMO_BASE_URL", "https://token-plan-cn.xiaomimimo.com/anthropic"
    )
    DEEPSEEK_API_KEY: str = os.getenv("DEEPSEEK_API_KEY", "")

    # --- 服务 ---
    HOST: str = os.getenv("HOST", "0.0.0.0")
    PORT: int = int(os.getenv("PORT", "8000"))

    # --- 数据目录 ---
    DATA_DIR: Path = ROOT_DIR / "data"
    MEMORY_DIR: Path = DATA_DIR / "memory"
    CONVERSATION_DB: Path = DATA_DIR / "conversation.db"
    PROVIDERS_YAML: Path = DATA_DIR / "providers.yaml"
    PERSONA_YAML: Path = DATA_DIR / "persona.yaml"
    CORRECTIONS_YAML: Path = DATA_DIR / "corrections.yaml"
    FEATURES_YAML: Path = DATA_DIR / "features.yaml"

    # --- STT ---
    WHISPER_MODEL_SIZE: str = os.getenv("WHISPER_MODEL_SIZE", "large-v3")
    STT_DEVICE: str = os.getenv("STT_DEVICE", "cuda")
    STT_LANGUAGE: str = os.getenv("STT_LANGUAGE", "")  # 空=自动检测，"zh"=强制中文，"en"=强制英文

    # --- TTS ---
    TTS_VOICE: str = os.getenv("TTS_VOICE", "zh-CN-XiaoxiaoNeural")

    # --- Streaming STT ---
    STT_STREAMING_MODEL: str = os.getenv(
        "STT_STREAMING_MODEL",
        str(DATA_DIR / "models" / "sherpa-onnx-streaming-zipformer-bilingual-zh-en-2023-02-20"),
    )

    # --- Voiceprint ---
    VOICEPRINT_MODEL: str = os.getenv(
        "VOICEPRINT_MODEL",
        str(DATA_DIR / "models" / "3dspeaker_speech_campplus_sv_zh_en_16k-common_advanced.onnx"),
    )
    VOICEPRINT_PATH: str = os.getenv("VOICEPRINT_PATH", str(DATA_DIR / "voiceprint.npy"))
    VOICEPRINT_THRESHOLD: float = float(os.getenv("VOICEPRINT_THRESHOLD", "0.6"))

    # --- VAD ---
    VAD_SILENCE_THRESHOLD_MS: int = int(os.getenv("VAD_SILENCE_THRESHOLD_MS", "1500"))

    # --- 日志 ---
    LOG_LEVEL: str = os.getenv("LOG_LEVEL", "INFO")
    LOG_BUFFER_SIZE: int = 1000

    @classmethod
    def validate(cls) -> None:
        """启动时校验配置。"""
        for d in [cls.DATA_DIR, cls.MEMORY_DIR]:
            d.mkdir(parents=True, exist_ok=True)


config = Config()
