# app/main.py
"""Ponto de entrada FastAPI — Inicialização, middlewares e rotas (/health, /api/v1/chat)."""
from __future__ import annotations

import logging
import time
from contextlib import asynccontextmanager
from typing import AsyncGenerator

from fastapi import Depends, FastAPI, HTTPException, Request, status
from fastapi.middleware.cors import CORSMiddleware
from fastapi.responses import JSONResponse

from app.config import get_settings
from app.schemas import ChatRequest, ChatResponse, HealthResponse
from app.security import verify_api_key
from app.rag_engine import get_rag_engine, rag_engine_lifespan
from app.slm_client import get_slm_client

# Configuração de logging
logging.basicConfig(
    level=logging.INFO,
    format="%(asctime)s | %(levelname)-8s | %(name)s | %(message)s",
    datefmt="%H:%M:%S",
)
logger = logging.getLogger("kyokushin-rag")


@asynccontextmanager
async def lifespan(app: FastAPI) -> AsyncGenerator[None, None]:
    """Gerencia ciclo de vida da aplicação (startup/shutdown)."""
    settings = get_settings()
    logger.info("🚀 Iniciando Kyokushin RAG Assistant — %s", settings.environment)

    # Startup: inicializa RAG Engine (Qdrant + FastEmbed)
    async with rag_engine_lifespan() as engine:
        health = await engine.health_check()
        logger.info("Qdrant: %s | Collection: %s", health.get("qdrant_connected"), health.get("collection_exists"))

        # Pré-carrega modelo SLM (opcional — lazy loading no primeiro request)
        slm = get_slm_client()
        slm_health = slm.health_check()
        logger.info("SLM: loaded=%s | path_exists=%s", slm_health["model_loaded"], slm_health["model_exists"])

        yield  # Aplicação roda aqui

    # Shutdown
    logger.info("🛑 Encerrando Kyokushin RAG Assistant")


# Cria aplicação FastAPI
app = FastAPI(
    title="Kyokushin RAG Assistant API",
    description="Assistente técnico especialista em Karatê Kyokushin via RAG híbrido + SLM local",
    version="0.1.0",
    docs_url="/docs" if get_settings().environment != "production" else None,
    redoc_url="/redoc" if get_settings().environment != "production" else None,
    lifespan=lifespan,
)

# CORS (ajustar origins em produção)
app.add_middleware(
    CORSMiddleware,
    allow_origins=["*"],  # Em produção: ["https://karatec.org", "https://app.karatec.org"]
    allow_credentials=True,
    allow_methods=["GET", "POST"],
    allow_headers=["*"],
)


# ------------------------------------------------------------
# Exception Handlers
# ------------------------------------------------------------
@app.exception_handler(HTTPException)
async def http_exception_handler(request: Request, exc: HTTPException) -> JSONResponse:
    """Padroniza erros HTTP."""
    return JSONResponse(
        status_code=exc.status_code,
        content={"error": exc.detail, "status_code": exc.status_code},
    )


@app.exception_handler(Exception)
async def generic_exception_handler(request: Request, exc: Exception) -> JSONResponse:
    """Captura exceções não tratadas."""
    logger.exception("Erro não tratado: %s", exc)
    return JSONResponse(
        status_code=status.HTTP_500_INTERNAL_SERVER_ERROR,
        content={"error": "Erro interno do servidor", "status_code": 500},
    )


# ------------------------------------------------------------
# Rotas Públicas
# ------------------------------------------------------------
@app.get("/health", response_model=HealthResponse, tags=["Health"])
async def health_check() -> HealthResponse:
    """
    Health check público (sem autenticação).
    Verifica Qdrant, coleção e modelo SLM.
    """
    engine = await get_rag_engine()
    rag_health = await engine.health_check()

    slm = get_slm_client()
    slm_health = slm.health_check()

    qdrant_ok = rag_health.get("qdrant_connected", False) and rag_health.get("collection_exists", False)
    model_ok = slm_health.get("model_loaded", False) or slm_health.get("model_exists", False)

    overall_status = "healthy" if (qdrant_ok and model_ok) else "degraded" if qdrant_ok else "unhealthy"

    return HealthResponse(
        status=overall_status,
        qdrant_connected=qdrant_ok,
        model_loaded=model_ok,
    )


# ------------------------------------------------------------
# Rotas Protegidas (X-API-Key)
# ------------------------------------------------------------
@app.post(
    "/api/v1/chat",
    response_model=ChatResponse,
    dependencies=[Depends(verify_api_key)],
    tags=["Chat"],
    summary="Chat com assistente Kyokushin (RAG + SLM)",
    description="""
    Envia uma pergunta técnica sobre Karatê Kyokushin.
    O sistema:
    1. Busca contexto relevante no Qdrant (busca híbrida dense + sparse BM25)
    2. Monta prompt com System Prompt anti-alucinação + contexto recuperado
    3. Gera resposta via SLM local (llama-cpp-python)
    4. Retorna resposta + fontes recuperadas para auditoria
    """,
)
async def chat_endpoint(request: ChatRequest) -> ChatResponse:
    """
    Endpoint principal de chat.

    Requer header: `X-API-Key: <sua-chave>`

    Exemplo de uso:
    ```bash
    curl -X POST http://localhost:8000/api/v1/chat \
      -H "X-API-Key: dev-secret-change-in-production" \
      -H "Content-Type: application/json" \
      -d '{"message": "Como executar o Ido Geiko 1?"}'
    ```
    """
    start_total = time.perf_counter()

    # 1. Busca híbrida no Qdrant
    engine = await get_rag_engine()
    sources = await engine.search_for_chat(
        query=request.message,
        top_k=request.top_k,
        score_threshold=request.score_threshold,
    )

    # 2. Gera resposta via SLM local
    slm = get_slm_client()
    generation = slm.generate(
        question=request.message,
        context_docs=sources,
    )

    total_latency_ms = int((time.perf_counter() - start_total) * 1000)

    # 3. Monta resposta com auditoria
    return ChatResponse(
        answer=generation.text,
        sources=sources,
        model=f"local-gguf:{get_settings().model_path.name}",
        tokens_used=generation.tokens_used,
        latency_ms=total_latency_ms,
    )


# ------------------------------------------------------------
# Entry point para desenvolvimento direto (python -m app.main)
# ------------------------------------------------------------
if __name__ == "__main__":
    import uvicorn

    settings = get_settings()
    uvicorn.run(
        "app.main:app",
        host=settings.api_host,
        port=settings.api_port,
        reload=settings.environment == "development",
        log_level="info",
    )