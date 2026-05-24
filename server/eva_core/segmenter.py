from __future__ import annotations


class SpeechSegmenter:
    SENTENCE_ENDINGS = set("。！？.!?")
    SOFT_ENDINGS = set("，,；;：:")

    def __init__(self, min_soft_chars: int = 12, max_chars: int = 32) -> None:
        self._text = ""
        self._min_soft_chars = min_soft_chars
        self._max_chars = max_chars

    def add(self, text: str) -> list[str]:
        self._text += text
        segments: list[str] = []

        while True:
            idx = self._find_boundary()
            if idx < 0:
                break
            segment = self._text[: idx + 1].strip()
            if self._has_content(segment):
                segments.append(segment)
            self._text = self._text[idx + 1 :]

        return segments

    def flush(self) -> str | None:
        remaining = self._text.strip()
        self._text = ""
        if self._has_content(remaining):
            return remaining
        return None

    def reset(self) -> None:
        self._text = ""

    def _find_boundary(self) -> int:
        for i, ch in enumerate(self._text):
            if ch in self.SENTENCE_ENDINGS:
                return i
            if ch in self.SOFT_ENDINGS and i + 1 >= self._min_soft_chars:
                return i
        if len(self._text) >= self._max_chars:
            return self._max_chars - 1
        return -1

    def _has_content(self, text: str) -> bool:
        if not text:
            return False
        endings = self.SENTENCE_ENDINGS | self.SOFT_ENDINGS
        return any(ch not in endings for ch in text)
