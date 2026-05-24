from __future__ import annotations


class SentenceBuffer:
    """累积流式文本，检测句尾标点，返回完整句子。"""

    SENTENCE_ENDINGS = set("。！？.!?")

    def __init__(self) -> None:
        self._text: str = ""

    def add(self, text: str) -> list[str]:
        """添加文本片段，返回已积累的完整句子列表。"""
        self._text += text
        sentences: list[str] = []
        while True:
            idx = -1
            for i, ch in enumerate(self._text):
                if ch in self.SENTENCE_ENDINGS:
                    idx = i
                    break
            if idx < 0:
                break
            sentence = self._text[: idx + 1].strip()
            # 跳过纯标点的"句子"
            if sentence and any(ch not in self.SENTENCE_ENDINGS for ch in sentence):
                sentences.append(sentence)
            self._text = self._text[idx + 1 :]
        return sentences

    def flush(self) -> str | None:
        """返回剩余缓冲文本（turn 结束）。"""
        remaining = self._text.strip()
        self._text = ""
        if remaining and any(ch not in self.SENTENCE_ENDINGS for ch in remaining):
            return remaining
        return None

    def reset(self) -> None:
        """中断时清空。"""
        self._text = ""
