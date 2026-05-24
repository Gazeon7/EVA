from __future__ import annotations

import logging
from pathlib import Path

import aiosqlite

logger = logging.getLogger("eva.brain.store")


class ConversationStore:
    """单一对话流存储（永恒对话，无 session）。"""

    def __init__(self, db_path: Path) -> None:
        self._db_path = db_path

    async def init(self) -> None:
        async with aiosqlite.connect(self._db_path) as db:
            await db.execute("""
                CREATE TABLE IF NOT EXISTS messages (
                    id INTEGER PRIMARY KEY AUTOINCREMENT,
                    role TEXT NOT NULL,
                    content TEXT NOT NULL,
                    ts TIMESTAMP DEFAULT CURRENT_TIMESTAMP
                )
            """)
            await db.commit()
        logger.info("Conversation store initialized: %s", self._db_path)

    async def save(self, role: str, content: str) -> None:
        async with aiosqlite.connect(self._db_path) as db:
            await db.execute(
                "INSERT INTO messages (role, content) VALUES (?, ?)",
                (role, content),
            )
            await db.commit()

    async def get_recent(self, limit: int = 20) -> list[tuple[str, str]]:
        """返回最近 limit 轮 [(role, content), ...]。"""
        async with aiosqlite.connect(self._db_path) as db:
            cursor = await db.execute(
                "SELECT role, content FROM messages ORDER BY id DESC LIMIT ?",
                (limit * 2,),
            )
            rows = await cursor.fetchall()
            return list(reversed(rows))
