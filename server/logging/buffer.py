from __future__ import annotations

import logging
from collections import deque
from dataclasses import dataclass, field
from datetime import datetime


@dataclass
class LogEntry:
    timestamp: str
    level: str
    logger_name: str
    message: str


class LogBuffer(logging.Handler):
    """环形缓冲日志处理器，保留最近 N 条。"""

    def __init__(self, max_size: int = 1000) -> None:
        super().__init__()
        self.buffer: deque[LogEntry] = deque(maxlen=max_size)

    def emit(self, record: logging.LogRecord) -> None:
        entry = LogEntry(
            timestamp=datetime.fromtimestamp(record.created).strftime(
                "%Y-%m-%d %H:%M:%S"
            ),
            level=record.levelname,
            logger_name=record.name,
            message=self.format(record),
        )
        self.buffer.append(entry)

    def get_recent(self, n: int = 50) -> list[dict]:
        entries = list(self.buffer)[-n:]
        return [
            {
                "timestamp": e.timestamp,
                "level": e.level,
                "logger": e.logger_name,
                "message": e.message,
            }
            for e in entries
        ]
