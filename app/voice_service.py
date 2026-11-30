# app/voice_service.py
"""[STUB FASE 2] Interface reservada para STT/TTS + filtro fonético Kyokushin.

Esta estrutura será implementada na Fase 2 para suporte a voz.
Não deve ser usada na Fase 1.
"""

from __future__ import annotations

from abc import ABC, abstractmethod
from dataclasses import dataclass
from typing import Any


@dataclass(slots=True)
class AudioInput:
    """Entrada de áudio para STT."""
    data: bytes
    sample_rate: int = 16000
    channels: int = 1
    format: str = "wav"


@dataclass(slots=True)
class TranscriptionResult:
    """Resultado da transcrição (STT)."""
    text: str
    language: str = "pt"
    confidence: float = 0.0
    duration_ms: int = 0


@dataclass(slots=True)
class TTSOutput:
    """Saída de síntese de voz (TTS)."""
    audio_data: bytes
    sample_rate: int = 22050
    format: str = "wav"


class STTEngine(ABC):
    """Interface abstrata para Speech-to-Text."""

    @abstractmethod
    async def transcribe(self, audio: AudioInput) -> TranscriptionResult:
        """Converte áudio em texto."""
        ...


class TTSEngine(ABC):
    """Interface abstrata para Text-to-Speech."""

    @abstractmethod
    async def synthesize(self, text: str, voice: str = "default") -> TTSOutput:
        """Converte texto em áudio."""
        ...


class PhoneticFilter:
    """
    Filtro fonético para terminologia Kyokushin (Fase 2).

    - Normaliza termos japoneses ouvidos no STT para Romaji oficial
    - Ex: "seiken chudan oi zuki" -> "Seiken Chudan Oi Tsuki"
    - Mapeamento carregado da base de conhecimento (Google Sheets)
    """

    def __init__(self) -> None:
        self._term_map: dict[str, str] = {}

    def load_terms(self, terms: dict[str, str]) -> None:
        """Carrega mapeamento fonético -> termo oficial."""
        self._term_map = {k.lower(): v for k, v in terms.items()}

    def normalize(self, text: str) -> str:
        """Normaliza termos técnicos no texto transcrito."""
        # Implementação simples: substituição por mapeamento
        # Fase 2: usar fuzzy matching + phonetic algorithms (metaphone, etc.)
        result = text
        for phonetic, official in self._term_map.items():
            # Case-insensitive replace básico
            import re
            result = re.sub(
                rf"\b{re.escape(phonetic)}\b",
                official,
                result,
                flags=re.IGNORECASE,
            )
        return result


# Instâncias globais (Fase 2)
stt_engine: STTEngine | None = None
tts_engine: TTSEngine | None = None
phonetic_filter = PhoneticFilter()


def get_voice_service() -> dict[str, Any]:
    """Retorna status dos serviços de voz (Fase 2)."""
    return {
        "stt_available": stt_engine is not None,
        "tts_available": tts_engine is not None,
        "phonetic_terms_loaded": len(phonetic_filter._term_map),
        "phase": "stub - Fase 2",
    }