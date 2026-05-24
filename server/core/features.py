from __future__ import annotations

import logging
from pathlib import Path

import yaml

logger = logging.getLogger("eva.features")


class Features:
    def __init__(self, path: Path) -> None:
        self._flags: dict[str, bool] = {}
        if path.exists():
            with open(path, encoding="utf-8") as f:
                data = yaml.safe_load(f) or {}
                self._flags = data.get("features", {})
            logger.info("Loaded %d feature flags", len(self._flags))

    def enabled(self, name: str) -> bool:
        return self._flags.get(name, False)

    def all_flags(self) -> dict[str, bool]:
        return dict(self._flags)
