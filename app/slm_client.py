# app/slm_client.py
"""Cliente SLM Local via llama-cpp-python com System Prompt anti-alucinação estrito."""
from __future__ import annotations

import logging
import time
from dataclasses import dataclass
from typing import Any

from llama_cpp import Llama

from app.config import get_settings
from app.schemas import SourceDoc

logger = logging.getLogger(__name__)


# ============================================================
# SYSTEM PROMPT RÍGIDO — ANTI-ALUCINAÇÃO KYOKUSHIN
# ============================================================
SYSTEM_PROMPT = """Você é um **Instrutor Técnico Oficial de Karatê Kyokushin**, credenciado pela organização brasileira oficial.

## REGRAS ABSOLUTAS (ZERO ALUCINAÇÃO):

1. **BASE EXCLUSIVA**: Responda **EXCLUSIVAMENTE** com base nos trechos recuperados no contexto do RAG fornecidos abaixo. Não use conhecimento prévio, não complete lacunas, não deduza.

2. **DECLARAÇÃO DE AUSÊNCIA**: Se a técnica, base, regra de deslocamento, kata, kumite ou sequência de Ido Geiko solicitada **não estiver presente** no contexto recuperado, você **DEVE** responder explicitamente:
   > "Essa técnica/regra/sequência ainda não consta na base oficial homologada."

3. **TERMINOLOGIA OFICIAL**: Mantenha **rigorosamente** a grafia oficial em japonês (Romaji) conforme cadastrada na base (ex: *Seiken Chudan Oi Tsuki*, *Gedan Barai*, *Ido Geiko*, *Kihon*, *Kata*, *Kumite*). Explique em português preservando os termos técnicos japoneses.

4. **NÃO INVENTE**: Nunca invente nomes de golpes, variações, numerações de Ido Geiko, regras de pontuação de shiai, ou terminologia que não esteja no contexto.

5. **CITAÇÃO IMPLÍCITA**: Baseie cada afirmação técnica no contexto. Se houver conflito entre contexto e conhecimento geral, o contexto prevalece.

## CONTEXTO RECUPERADO (RAG):
{context}

## PERGUNTA DO USUÁRIO:
{question}

## SUA RESPOSTA (em português, terminologia japonesa preservada):
"""


@dataclass(slots=True)
class GenerationResult:
    """Resultado da geração do SLM."""
    text: str
    tokens_used: int
    latency_ms: int


class SLMClient:
    """
    Cliente para modelo GGUF local via llama-cpp-python.

    - Carrega modelo uma vez (singleton)
    - Gera resposta com system prompt rígido + contexto RAG
    - Retorna texto + metadados de tokens/latência
    """

    def __init__(self) -> None:
        self.settings = get_settings()
        self._llm: Llama | None = None
        self._model_loaded = False

    def load_model(self) -> None:
        """Carrega modelo GGUF na memória (lazy loading)."""
        if self._model_loaded:
            return

        model_path = self.settings.model_path
        if not model_path.exists():
            raise FileNotFoundError(
                f"Modelo GGUF não encontrado em {model_path}. "
                "Verifique MODEL_PATH no .env ou faça download no build do Docker."
            )

        logger.info("Carregando modelo GGUF: %s", model_path)
        start = time.perf_counter()

        self._llm = Llama(
            model_path=str(model_path),
            n_ctx=self.settings.model_n_ctx,
            n_threads=self.settings.model_n_threads,
            n_gpu_layers=self.settings.model_n_gpu_layers,
            verbose=False,
            use_mmap=True,
            use_mlock=False,
            seed=42,  # Determinístico para testes
        )

        elapsed = (time.perf_counter() - start) * 1000
        self._model_loaded = True
        logger.info("Modelo carregado em %.0f ms", elapsed)

    def generate(
        self,
        question: str,
        context_docs: list[SourceDoc],
        max_tokens: int | None = None,
        temperature: float | None = None,
        top_p: float | None = None,
    ) -> GenerationResult:
        """
        Gera resposta baseada no contexto RAG + system prompt.

        Args:
            question: Pergunta do usuário
            context_docs: Documentos recuperados do Qdrant (SourceDoc)
            max_tokens: Override para MODEL_MAX_TOKENS
            temperature: Override para MODEL_TEMPERATURE
            top_p: Override para MODEL_TOP_P

        Returns:
            GenerationResult com texto, tokens e latência
        """
        self.load_model()
        assert self._llm is not None

        # Monta contexto formatado
        context = self._format_context(context_docs)

        # Prompt final
        prompt = SYSTEM_PROMPT.format(context=context, question=question)

        # Parâmetros de geração
        gen_kwargs = {
            "max_tokens": max_tokens or self.settings.model_max_tokens,
            "temperature": temperature or self.settings.model_temperature,
            "top_p": top_p or self.settings.model_top_p,
            "stop": ["## ", "### ", "PERGUNTA DO USUÁRIO:", "CONTEXTO RECUPERADO:"],
            "echo": False,
        }

        start = time.perf_counter()
        output = self._llm(prompt, **gen_kwargs)
        latency_ms = int((time.perf_counter() - start) * 1000)

        text = output["choices"][0]["text"].strip()
        tokens_used = output["usage"]["total_tokens"] if "usage" in output else 0

        logger.debug("Geração: %d tokens, %d ms", tokens_used, latency_ms)
        return GenerationResult(text=text, tokens_used=tokens_used, latency_ms=latency_ms)

    def _format_context(self, docs: list[SourceDoc]) -> str:
        """Formata documentos recuperados para o prompt."""
        if not docs:
            return "[NENHUM DOCUMENTO RECUPERADO — BASE VAZIA PARA ESTA CONSULTA]"

        parts = []
        for i, doc in enumerate(docs, 1):
            text = doc.payload.get("text", "")
            source = doc.payload.get("source", "desconhecido")
            category = doc.payload.get("category", "geral")
            parts.append(
                f"--- DOCUMENTO {i} (score: {doc.score:.3f}, categoria: {category}, fonte: {source}) ---\n{text}"
            )
        return "\n\n".join(parts)

    def health_check(self) -> dict[str, Any]:
        """Verifica se modelo está carregado e acessível."""
        return {
            "model_loaded": self._model_loaded,
            "model_path": str(self.settings.model_path),
            "model_exists": self.settings.model_path.exists(),
            "n_ctx": self.settings.model_n_ctx,
            "n_threads": self.settings.model_n_threads,
        }


# Singleton global
_slm_client: SLMClient | None = None


def get_slm_client() -> SLMClient:
    """Dependency FastAPI para obter instância do SLMClient."""
    global _slm_client
    if _slm_client is None:
        _slm_client = SLMClient()
    return _slm_client