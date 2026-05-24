from __future__ import annotations

from dataclasses import dataclass, field

PROTOCOL_VERSION = 1

# 消息类型常量
class MsgType:
    # S→C
    HELLO = "hello"
    USER_TEXT = "user_text"
    CHUNK = "chunk"
    DONE = "done"
    INTERRUPTED = "interrupted"
    ERROR = "error"
    # C→S
    CHAT = "chat"
    INTERRUPT = "interrupt"
    SPEECH_START = "speech_start"
    SPEECH_END = "speech_end"
    SET_LANGUAGE = "set_language"

    # STT (S→C)
    STT_PARTIAL = "stt_partial"
    STT_FINAL = "stt_final"

    # Voiceprint (S→C)
    VOICEPRINT_ACCEPT = "voiceprint_accept"
    VOICEPRINT_REJECT = "voiceprint_reject"
    VOICEPRINT_ENROLL_OK = "voiceprint_enroll_ok"

    # C→S binary audio (raw PCM, not JSON)
    AUDIO = "audio"

    # TTS (S→C binary MP3)
    TTS_AUDIO = "tts_audio"


@dataclass
class WSMessage:
    type: str
    version: int = PROTOCOL_VERSION
    data: dict = field(default_factory=dict)

    def to_dict(self) -> dict:
        return {"type": self.type, "version": self.version, "data": self.data}

    @classmethod
    def from_dict(cls, d: dict) -> WSMessage:
        return cls(
            type=d.get("type", ""),
            version=d.get("version", PROTOCOL_VERSION),
            data=d.get("data", {}),
        )
