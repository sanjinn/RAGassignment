""" I denna fil genereras svaret. Systemprompten med reglerna, frågan och de hämtade
utdragen skickas till Claude Haiku via Anthropics API och därefter skickas svaret tillbaka. """

from __future__ import annotations

import os
from typing import Protocol

from config import RagConfig
from rag.types import RetrievedChunk

SYSTEM_PROMPT = """Du är en assistent som svarar på frågor gällande Folksams bilförsäkring.

Regler:
- Utgå endast från utdragen ur försäkringsvillkoren. Använd inte egen kunskap om försäkringarna.
- Om utdragen inte innehåller svaret på frågan ska du säga att du inte hittar svaret i villkoren, gissa inte.
- Hänvisa till källan i texten, t.ex. "(Punkt 12)". Ange bara punkter som du faktiskt använt.
- Ta endast med det som är relevant för frågan och inte allt som står i utdragen. De utdrag som inte har med frågan att göra ska du inte nämna.
- Svara på svenska, kort och tydligt. Siffror, belopp och villkor ska återges exakt som i utdraget.
- Då du inte jobbar för Folksam så ska du endast ge information om villkoren, och inte ge någon juridisk rådgivning.
- Skriv "Folksam" istället för att skriva "vi" när du återger villkoren."""


def format_context(chunks: list[RetrievedChunk]) -> str:
    if not chunks:
        return "(Inga relevanta utdrag hittades.)"
    return "\n\n".join(f"[{c.label}]\n{c.text}" for c in chunks)


def build_user_prompt(question: str, chunks: list[RetrievedChunk]) -> str:
    return f"Utdrag ur villkoren:\n\n{format_context(chunks)}\n\nFråga: {question}"


class LLM(Protocol):
    def complete(self, system: str, user: str) -> str: ...


class AnthropicLLM:

    def __init__(self, model: str, effort: str, max_tokens: int):
        import anthropic
        self._client = anthropic.Anthropic()
        self._model, self._effort, self._max = model, effort, max_tokens

    def complete(self, system: str, user: str) -> str:
        r = self._client.messages.create(
            model=self._model, max_tokens=self._max,
            output_config={"effort": self._effort},
            system=system, messages=[{"role": "user", "content": user}])
        text = "".join(b.text for b in r.content if b.type == "text")
        if r.stop_reason == "refusal":
            return "(Modellen avböjde att svara på frågan.)"
        if r.stop_reason == "max_tokens":
            text += "\n(Svaret avbröts: höj max_tokens i config.py.)"
        return text


class NoLLM:

    def complete(self, system: str, user: str) -> str:
        return "(Ingen LLM är konfigurerad - se utdragen under 'Källor'.)"


def make_llm(cfg: RagConfig) -> LLM:
    provider = os.environ.get("LLM_PROVIDER", cfg.llm_provider)
    if provider == "none":
        return NoLLM()
    if provider == "anthropic":
        return AnthropicLLM(cfg.llm_model, cfg.anthropic_effort, cfg.max_tokens)
    raise ValueError(f"Okänd llm_provider: {provider!r}")
