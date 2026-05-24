from __future__ import annotations

from collections import deque
from dataclasses import dataclass, field
from datetime import datetime
from typing import Any


@dataclass
class DebugEvent:
    seq: int
    timestamp: str
    category: str
    event: str
    state: str
    generation: int
    details: dict[str, Any] = field(default_factory=dict)


class DebugTimeline:
    def __init__(self, max_size: int = 500) -> None:
        self._events: deque[DebugEvent] = deque(maxlen=max_size)
        self._seq = 0

    def record(
        self,
        *,
        category: str,
        event: str,
        state: str,
        generation: int,
        **details: Any,
    ) -> None:
        self._seq += 1
        self._events.append(
            DebugEvent(
                seq=self._seq,
                timestamp=datetime.now().isoformat(timespec="milliseconds"),
                category=category,
                event=event,
                state=state,
                generation=generation,
                details={k: v for k, v in details.items() if v is not None},
            )
        )

    def recent(self, n: int = 100) -> list[dict[str, Any]]:
        events = list(self._events)[-n:]
        return [
            {
                "seq": event.seq,
                "timestamp": event.timestamp,
                "category": event.category,
                "event": event.event,
                "state": event.state,
                "generation": event.generation,
                "details": event.details,
            }
            for event in events
        ]

    def clear(self) -> None:
        self._events.clear()
