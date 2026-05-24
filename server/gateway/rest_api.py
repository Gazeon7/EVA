from __future__ import annotations

from fastapi import APIRouter, Request
from fastapi.responses import PlainTextResponse

from server.core.features import Features
from server.logging.buffer import LogBuffer

router = APIRouter()


@router.get("/api/health")
async def health(request: Request):
    features: Features = request.app.state.features
    manager = request.app.state.ws_manager
    return {
        "status": "ok",
        "ws_connected": manager.connected,
        "features": features.all_flags(),
    }


@router.get("/api/features")
async def get_features(request: Request):
    features: Features = request.app.state.features
    return features.all_flags()


@router.get("/admin/logs")
async def get_logs(request: Request, n: int = 50):
    log_buffer: LogBuffer = request.app.state.log_buffer
    return log_buffer.get_recent(n)


@router.get("/admin/eva-core")
async def get_eva_core_snapshot(request: Request):
    manager = request.app.state.ws_manager
    return manager.runtime.debug_snapshot()


@router.get("/admin/eva-core/events")
async def get_eva_core_events(request: Request, n: int = 100):
    manager = request.app.state.ws_manager
    return manager.runtime.get_debug_events(n)


@router.post("/admin/eva-core/events/clear")
async def clear_eva_core_events(request: Request):
    manager = request.app.state.ws_manager
    manager.runtime.clear_debug_events()
    return {"status": "ok"}


# --- Voiceprint ---


@router.post("/api/voiceprint/enroll")
async def voiceprint_enroll(request: Request):
    """注册声纹：接收原始 PCM (16kHz mono 16bit) 二进制 body。"""
    pcm_data = await request.body()
    if not pcm_data:
        return PlainTextResponse("empty body", status_code=400)
    manager = request.app.state.ws_manager
    vp = manager.runtime._voiceprint
    if vp is None:
        return PlainTextResponse("voiceprint not configured", status_code=400)
    vp.enroll(pcm_data)
    return {"status": "enrolled"}


@router.get("/api/voiceprint/status")
async def voiceprint_status(request: Request):
    manager = request.app.state.ws_manager
    vp = manager.runtime._voiceprint
    if vp is None:
        return {"enrolled": False, "configured": False}
    return {"enrolled": vp.is_enrolled, "configured": True}


@router.delete("/api/voiceprint")
async def voiceprint_delete(request: Request):
    manager = request.app.state.ws_manager
    vp = manager.runtime._voiceprint
    if vp is not None:
        vp.clear()
    return {"status": "cleared"}


@router.get("/admin/eva-core/debug")
async def get_debug_page():
    from fastapi.responses import FileResponse

    return FileResponse("frontend/debug.html")
