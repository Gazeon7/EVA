from __future__ import annotations

import logging

from fastapi import FastAPI, WebSocket
from fastapi.staticfiles import StaticFiles

from server.config import config
from server.core.features import Features
from server.gateway.middleware import setup_middleware
from server.gateway.rest_api import router as rest_router
from server.gateway.ws_handler import manager as ws_manager
from server.logging.buffer import LogBuffer
from server.logging.logger import setup_logging

# --- 启动校验 ---
config.validate()

# --- 日志 ---
setup_logging(config.LOG_LEVEL)
log_buffer = LogBuffer(max_size=config.LOG_BUFFER_SIZE)
logging.root.addHandler(log_buffer)
logger = logging.getLogger("eva")

# --- FastAPI ---
app = FastAPI(title="EVA", version="0.1.0")
setup_middleware(app)

# --- 状态 ---
app.state.features = Features(config.FEATURES_YAML)
app.state.log_buffer = log_buffer
app.state.ws_manager = ws_manager

# --- 路由 ---
app.include_router(rest_router)

# --- 前端静态文件 ---
app.mount("/static", StaticFiles(directory="frontend"), name="static")


@app.on_event("startup")
async def startup() -> None:
    logger.info("EVA starting on %s:%d", config.HOST, config.PORT)
    logger.info("Features: %s", app.state.features.all_flags())

    # 初始化 BrainEngine
    from server.brain.engine import BrainEngine

    brain = BrainEngine(
        persona_path=config.PERSONA_YAML,
        providers_path=str(config.PROVIDERS_YAML),
        corrections_path=config.CORRECTIONS_YAML,
        db_path=config.CONVERSATION_DB,
    )
    await brain.init()
    ws_manager.set_brain(brain)
    logger.info("BrainEngine initialized")

    # 初始化 STT pipeline（流式 + 可选声纹验证）
    if app.state.features.enabled("stt"):
        from server.stt.pipeline import STTPipeline
        from server.stt.sensevoice_engine import StreamingEngine

        stt_engine = StreamingEngine(
            model_dir=config.STT_STREAMING_MODEL,
            device=config.STT_DEVICE,
        )
        logger.info("StreamingEngine loaded from %s", config.STT_STREAMING_MODEL)

        voiceprint = None
        if app.state.features.enabled("speaker_verification"):
            from server.stt.voiceprint import VoiceprintEngine

            voiceprint = VoiceprintEngine(
                model_path=config.VOICEPRINT_MODEL,
                voiceprint_path=config.VOICEPRINT_PATH,
                threshold=config.VOICEPRINT_THRESHOLD,
            )
            ws_manager.runtime.set_voiceprint(voiceprint)
            logger.info("VoiceprintEngine loaded: enrolled=%s", voiceprint.is_enrolled)

        stt = STTPipeline(
            engine=stt_engine,
            voiceprint=voiceprint,
            language=config.STT_LANGUAGE,
        )
        ws_manager.set_stt_pipeline(stt)
        logger.info("STT streaming pipeline initialized")

    # 初始化唤醒词引擎
    if app.state.features.enabled("wake_word"):
        from server.wakeup.engine import WakeWordEngine

        ww = WakeWordEngine(model_dir=config.STT_STREAMING_MODEL)
        ws_manager.runtime.set_wake_word_engine(ww)
        logger.info("WakeWordEngine initialized")

    # 初始化 TTS 引擎
    if app.state.features.enabled("tts"):
        from server.tts.engine import TTSEngine

        tts = TTSEngine(voice=config.TTS_VOICE)
        ws_manager.set_tts(tts)
        logger.info("TTS engine initialized: %s", config.TTS_VOICE)


@app.websocket("/ws")
async def websocket_endpoint(ws: WebSocket) -> None:
    await ws_manager.connect(ws)
    await ws_manager.handle()


@app.get("/")
async def root():
    from fastapi.responses import FileResponse

    return FileResponse("frontend/index.html")
