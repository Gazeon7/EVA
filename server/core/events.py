from __future__ import annotations

import asyncio
import logging
from collections import defaultdict
from collections.abc import Callable, Coroutine
from typing import Any

logger = logging.getLogger("eva.events")

Handler = Callable[..., Coroutine[Any, Any, None]]


class EventBus:
    """事件总线 — 所有 handler 异步 fire-and-forget，不阻塞主流程。"""

    def __init__(self) -> None:
        self._handlers: dict[str, list[Handler]] = defaultdict(list)

    def on(self, event: str, handler: Handler) -> None:
        self._handlers[event].append(handler)

    async def _safe_run(self, handler: Handler, data: dict) -> None:
        try:
            await handler(**data)
        except Exception:
            logger.exception("Event handler %s failed", handler.__name__)

    async def emit(self, event: str, **data: Any) -> None:
        for handler in self._handlers.get(event, []):
            asyncio.create_task(self._safe_run(handler, data))


bus = EventBus()
