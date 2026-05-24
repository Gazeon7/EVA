from __future__ import annotations

import logging
from pathlib import Path

import yaml

logger = logging.getLogger("eva.brain.postprocess")


class STTPostProcessor:
    """STT 后处理：自定义字典纠正。"""

    def __init__(self, corrections_path: Path) -> None:
        self._corrections: dict[str, str] = {}
        if corrections_path.exists():
            with open(corrections_path, encoding="utf-8") as f:
                data = yaml.safe_load(f) or {}
                self._corrections = data.get("corrections", {})
            if self._corrections:
                logger.info("Loaded %d STT corrections", len(self._corrections))

    def process(self, text: str) -> str:
        corrected = text
        for wrong, right in self._corrections.items():
            corrected = corrected.replace(wrong, right)
        return corrected
