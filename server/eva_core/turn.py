from __future__ import annotations

from dataclasses import dataclass


@dataclass
class ActiveTurn:
    generation: int
    user_text: str
    generated_text: str = ""
    spoken_text: str = ""
    queued_text: str = ""
    interrupted: bool = False

    @property
    def unspoken_text(self) -> str:
        if not self.generated_text:
            return ""
        if self.spoken_text and self.generated_text.startswith(self.spoken_text):
            return self.generated_text[len(self.spoken_text) :].strip()
        return self.generated_text.strip()


@dataclass
class InterruptedTurn:
    original_user_text: str
    generated_text: str
    spoken_text: str
    unspoken_text: str
    new_user_text: str | None = None
