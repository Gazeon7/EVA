from __future__ import annotations

import asyncio
import json
import logging

from fastapi import WebSocket, WebSocketDisconnect

from server.eva_core import VoiceRuntime
from server.gateway.protocol import PROTOCOL_VERSION, MsgType, WSMessage

logger = logging.getLogger("eva.ws")


class ConnectionManager:
    """WebSocket 连接管理器，只负责传输和协议分发。"""

    def __init__(self) -> None:
        self._ws: WebSocket | None = None
        self._lock = asyncio.Lock()
        self._connection_gen: int = 0
        self._runtime = VoiceRuntime(
            send_message=self.send_message,
            send_bytes=self._send_bytes,
        )

    @property
    def connected(self) -> bool:
        return self._ws is not None

    @property
    def runtime(self) -> VoiceRuntime:
        return self._runtime

    def set_stt_pipeline(self, pipeline) -> None:
        self._runtime.set_stt_pipeline(pipeline)

    def set_brain(self, brain) -> None:
        self._runtime.set_brain(brain)

    def set_tts(self, tts) -> None:
        self._runtime.set_tts(tts)

    async def connect(self, ws: WebSocket) -> None:
        await ws.accept()
        self._ws = ws
        self._connection_gen += 1
        logger.info("WebSocket connected")

        await self._send_raw(
            WSMessage(
                type=MsgType.HELLO,
                data={
                    "version": PROTOCOL_VERSION,
                    "features": self._runtime.connected_features,
                },
            ).to_dict()
        )

    async def disconnect(self) -> None:
        self._ws = None
        logger.info("WebSocket disconnected")

    async def _send_raw(self, data: dict) -> None:
        if not self._ws:
            return
        async with self._lock:
            try:
                await self._ws.send_json(data)
            except Exception:
                logger.warning("Failed to send WS message")

    async def _send_bytes(self, data: bytes) -> None:
        if not self._ws:
            return
        async with self._lock:
            try:
                await self._ws.send_bytes(data)
            except Exception:
                logger.warning("Failed to send WS binary")

    async def send_message(self, msg: WSMessage) -> None:
        await self._send_raw(msg.to_dict())

    async def handle(self) -> None:
        if not self._ws:
            return

        my_gen = self._connection_gen
        ws = self._ws

        try:
            while True:
                message = await ws.receive()

                if my_gen != self._connection_gen:
                    break

                if "text" in message:
                    msg = WSMessage.from_dict(json.loads(message["text"]))
                    await self._handle_text_message(msg)
                elif "bytes" in message:
                    self._runtime.feed_audio(message["bytes"])

        except WebSocketDisconnect:
            logger.info("WebSocket client disconnected")
        except RuntimeError as e:
            if "disconnect" in str(e).lower():
                logger.info("WebSocket client disconnected: %s", e)
            else:
                logger.exception("WebSocket error")
        except Exception:
            logger.exception("WebSocket error")
        finally:
            await self.disconnect()

    async def _handle_text_message(self, msg: WSMessage) -> None:
        if msg.type == MsgType.CHAT:
            text = msg.data.get("text", "")
            asyncio.create_task(self._runtime.handle_text_input(text))
        elif msg.type == MsgType.INTERRUPT:
            await self._runtime.interrupt()
        elif msg.type == MsgType.SPEECH_START:
            await self._runtime.handle_speech_start()
        elif msg.type == MsgType.SPEECH_END:
            await self._runtime.handle_speech_end()
        elif msg.type == MsgType.SET_LANGUAGE:
            self._runtime.set_language(msg.data.get("language", ""))


manager = ConnectionManager()
