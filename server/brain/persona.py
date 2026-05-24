from __future__ import annotations

import logging
from pathlib import Path

import yaml

logger = logging.getLogger("eva.brain.persona")


class PersonaLoader:
    """加载 persona.yaml，组装系统提示词。"""

    def __init__(self, path: Path) -> None:
        self._path = path
        self._data: dict = {}

    def load(self) -> None:
        with open(self._path, encoding="utf-8") as f:
            self._data = yaml.safe_load(f)["persona"]
        logger.info("Persona loaded: %s", self._data.get("name", "?"))

    def build_system_prompt(self) -> str:
        p = self._data
        lines = [
            f"你是{p['name']}。{p['base_tone']}。",
            "",
            "硬性约束（必须遵守）：",
        ]
        for principle in p.get("principles", []):
            lines.append(f"- {principle}")
        lines.append("")
        lines.append("用户输入来自语音识别，可能包含错别字或识别错误。根据上下文合理推断用户的真实意图，不要逐字照搬错误。")
        lines.append("")
        traits = "、".join(p.get("traits", []))
        lines.append(f"性格: {traits}")
        lines.append("")
        modes = p.get("modes", {})
        lines.append(f"模式: {modes.get('chat', '')}")
        return "\n".join(lines)
