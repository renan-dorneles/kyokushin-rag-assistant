# app/schemas.py
"""Modelos Pydantic para contratos da API (Request/Response)."""
from datetime import datetime
from typing import Annotated, Any, Literal
from pydantic import BaseModel, Field, ConfigDict


class SourceDoc(BaseModel):
    """Documento fonte recuperado do Qdrant para auditoria."""
    model_config = ConfigDict(extra="ignore")

    id: str = Field(..., description="ID único do ponto no Qdrant")
    collection: str = Field(..., description="Nome da coleção")
    score: float = Field(..., description="Score de similaridade híbrida (0-1)")
    payload: dict[str, Any] = Field(..., description="Payload original do documento")
    content_preview: str = Field(..., description="Prévia do conteúdo (primeiros 500 chars)")


class ChatRequest(BaseModel):
    """Requisição de chat para o endpoint /api/v1/chat."""
    model_config = ConfigDict(extra="forbid")

    message: str = Field(
        ...,
        min_length=1,
        max_length=2000,
        description="Pergunta ou solicitação do usuário (ex: 'Como executar Ido Geiko 1?')"
    )
    top_k: int | None = Field(
        default=None,
        ge=1,
        le=20,
        description="Sobrescreve RAG_TOP_K padrão para esta query"
    )
    score_threshold: float | None = Field(
        default=None,
        ge=0.0,
        le=1.0,
        description="Sobrescreve RAG_SCORE_THRESHOLD padrão"
    )
    stream: bool = Field(
        default=False,
        description="Se verdadeiro, retorna streaming (SSE) — Fase 2"
    )


class ChatResponse(BaseModel):
    """Resposta do chat com metadados de auditoria."""
    model_config = ConfigDict(extra="ignore")

    answer: str = Field(..., description="Resposta gerada pelo SLM baseada no contexto RAG")
    sources: list[SourceDoc] = Field(
        default_factory=list,
        description="Documentos recuperados do Qdrant que fundamentam a resposta"
    )
    model: str = Field(..., description="Identificador do modelo SLM usado")
    tokens_used: int | None = Field(default=None, description="Tokens aproximados usados")
    latency_ms: int = Field(..., description="Latência total da requisição em ms")
    timestamp: datetime = Field(default_factory=datetime.utcnow, description="Timestamp UTC da resposta")


class HealthResponse(BaseModel):
    """Resposta do health check."""
    model_config = ConfigDict(extra="ignore")

    status: Literal["healthy", "degraded", "unhealthy"] = Field(...)
    version: str = Field(default="0.1.0")
    qdrant_connected: bool = Field(...)
    model_loaded: bool = Field(...)
    timestamp: datetime = Field(default_factory=datetime.utcnow)


class ETLStats(BaseModel):
    """Estatísticas do pipeline ETL."""
    model_config = ConfigDict(extra="ignore")

    total_rows_processed: int = 0
    rows_approved: int = 0
    rows_rejected: int = 0
    documents_upserted: int = 0
    documents_deleted: int = 0
    errors: list[str] = Field(default_factory=list)
    duration_seconds: float = 0.0