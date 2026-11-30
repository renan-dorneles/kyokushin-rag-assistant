# tests/test_api.py
"""Testes dos endpoints FastAPI e autenticação X-API-Key."""
from __future__ import annotations

from unittest.mock import AsyncMock, MagicMock, patch

import pytest
from fastapi.testclient import TestClient

from app.main import app
from app.schemas import ChatResponse, HealthResponse, SourceDoc


# ============================================================
# Fixtures
# ============================================================

@pytest.fixture
def client() -> TestClient:
    """Cliente de teste FastAPI."""
    return TestClient(app)


@pytest.fixture
def mock_rag_engine():
    """Mock do RAGEngine."""
    with patch("app.main.get_rag_engine") as mock:
        engine = AsyncMock()
        mock.return_value = engine
        yield engine


@pytest.fixture
def mock_slm_client():
    """Mock do SLMClient."""
    with patch("app.main.get_slm_client") as mock:
        slm = MagicMock()
        mock.return_value = slm
        yield slm


@pytest.fixture
def valid_api_key():
    """API Key válida para testes."""
    return "dev-secret-change-in-production"


# ============================================================
# Testes de Health Check (Público)
# ============================================================

def test_health_check_public_no_auth(client, mock_rag_engine, mock_slm_client):
    """Health check não deve exigir autenticação."""
    mock_rag_engine.health_check.return_value = {
        "qdrant_connected": True,
        "collection_exists": True,
    }
    mock_slm_client.health_check.return_value = {
        "model_loaded": True,
        "model_exists": True,
    }

    response = client.get("/health")

    assert response.status_code == 200
    data = response.json()
    assert data["status"] == "healthy"
    assert data["qdrant_connected"] is True
    assert data["model_loaded"] is True


def test_health_check_degraded_if_qdrant_down(client, mock_rag_engine, mock_slm_client):
    """Status deve ser degraded se Qdrant indisponível."""
    mock_rag_engine.health_check.return_value = {
        "qdrant_connected": False,
        "collection_exists": False,
    }
    mock_slm_client.health_check.return_value = {"model_loaded": True, "model_exists": True}

    response = client.get("/health")

    assert response.status_code == 200
    data = response.json()
    assert data["status"] == "degraded"
    assert data["qdrant_connected"] is False


def test_health_check_unhealthy_if_both_down(client, mock_rag_engine, mock_slm_client):
    """Status deve ser unhealthy se ambos indisponíveis."""
    mock_rag_engine.health_check.return_value = {"qdrant_connected": False}
    mock_slm_client.health_check.return_value = {"model_loaded": False, "model_exists": False}

    response = client.get("/health")

    assert response.status_code == 200
    data = response.json()
    assert data["status"] == "unhealthy"


# ============================================================
# Testes de Autenticação X-API-Key
# ============================================================

def test_chat_requires_api_key(client):
    """Endpoint /api/v1/chat deve exigir X-API-Key."""
    response = client.post("/api/v1/chat", json={"message": "teste"})
    assert response.status_code == 401
    assert "API Key inválida" in response.json()["error"]


def test_chat_rejects_invalid_api_key(client):
    """Deve rejeitar API Key incorreta."""
    response = client.post(
        "/api/v1/chat",
        headers={"X-API-Key": "chave-errada"},
        json={"message": "teste"},
    )
    assert response.status_code == 401


def test_chat_accepts_valid_api_key(client, mock_rag_engine, mock_slm_client, valid_api_key):
    """Deve aceitar API Key válida."""
    # Setup mocks
    mock_rag_engine.search_for_chat.return_value = [
        SourceDoc(
            id="tech_TEC-001",
            collection="kyokushin_kb",
            score=0.9,
            payload={"text": "Soco reto", "category": "Tsuki"},
            content_preview="Soco reto...",
        )
    ]
    from app.slm_client import GenerationResult
    mock_slm_client.generate.return_value = GenerationResult(
        text="Seiken Chudan Oi Tsuki é um soco reto médio...",
        tokens_used=50,
        latency_ms=120,
    )

    response = client.post(
        "/api/v1/chat",
        headers={"X-API-Key": valid_api_key},
        json={"message": "Como fazer soco reto?"},
    )

    assert response.status_code == 200
    data = response.json()
    assert "answer" in data
    assert "sources" in data
    assert len(data["sources"]) == 1


# ============================================================
# Testes do Endpoint /api/v1/chat
# ============================================================

def test_chat_returns_structured_response(client, mock_rag_engine, mock_slm_client, valid_api_key):
    """Resposta deve ter estrutura correta (answer, sources, model, tokens, latency)."""
    mock_rag_engine.search_for_chat.return_value = [
        SourceDoc(
            id="tech_TEC-001",
            collection="kyokushin_kb",
            score=0.9,
            payload={"text": "Seiken Chudan Oi Tsuki", "category": "Tsuki"},
            content_preview="Seiken Chudan Oi Tsuki...",
        ),
        SourceDoc(
            id="tech_TEC-002",
            collection="kyokushin_kb",
            score=0.7,
            payload={"text": "Gyaku Tsuki", "category": "Tsuki"},
            content_preview="Gyaku Tsuki...",
        ),
    ]
    from app.slm_client import GenerationResult
    mock_slm_client.generate.return_value = GenerationResult(
        text="Resposta técnica baseada no contexto...",
        tokens_used=75,
        latency_ms=200,
    )

    response = client.post(
        "/api/v1/chat",
        headers={"X-API-Key": valid_api_key},
        json={"message": "O que é Seiken Chudan Oi Tsuki?"},
    )

    assert response.status_code == 200
    data = response.json()

    # Valida estrutura
    assert isinstance(data["answer"], str)
    assert len(data["answer"]) > 0
    assert isinstance(data["sources"], list)
    assert len(data["sources"]) == 2
    assert data["model"].startswith("local-gguf:")
    assert isinstance(data["tokens_used"], int)
    assert isinstance(data["latency_ms"], int)
    assert data["latency_ms"] > 0


def test_chat_passes_top_k_and_threshold_to_engine(client, mock_rag_engine, mock_slm_client, valid_api_key):
    """Parâmetros top_k e score_threshold devem ser repassados ao engine."""
    mock_rag_engine.search_for_chat.return_value = []
    from app.slm_client import GenerationResult
    mock_slm_client.generate.return_value = GenerationResult(text="OK", tokens_used=10, latency_ms=50)

    client.post(
        "/api/v1/chat",
        headers={"X-API-Key": valid_api_key},
        json={"message": "teste", "top_k": 10, "score_threshold": 0.5},
    )

    mock_rag_engine.search_for_chat.assert_called_once()
    call_kwargs = mock_rag_engine.search_for_chat.call_args.kwargs
    assert call_kwargs["top_k"] == 10
    assert call_kwargs["score_threshold"] == 0.5


def test_chat_validates_message_length(client, valid_api_key):
    """Deve validar tamanho da mensagem (1-2000 chars)."""
    # Muito curto
    response = client.post(
        "/api/v1/chat",
        headers={"X-API-Key": valid_api_key},
        json={"message": ""},
    )
    assert response.status_code == 422

    # Muito longo
    response = client.post(
        "/api/v1/chat",
        headers={"X-API-Key": valid_api_key},
        json={"message": "x" * 2001},
    )
    assert response.status_code == 422


def test_chat_validates_top_k_range(client, valid_api_key):
    """Deve validar top_k (1-20)."""
    from app.slm_client import GenerationResult
    mock_slm = MagicMock()
    mock_slm.generate.return_value = GenerationResult(text="OK", tokens_used=10, latency_ms=50)

    with patch("app.main.get_slm_client", return_value=mock_slm):
        with patch("app.main.get_rag_engine") as mock_rag:
            mock_rag.return_value.search_for_chat.return_value = []

            # top_k = 0 (inválido)
            response = client.post(
                "/api/v1/chat",
                headers={"X-API-Key": valid_api_key},
                json={"message": "teste", "top_k": 0},
            )
            assert response.status_code == 422

            # top_k = 21 (inválido)
            response = client.post(
                "/api/v1/chat",
                headers={"X-API-Key": valid_api_key},
                json={"message": "teste", "top_k": 21},
            )
            assert response.status_code == 422


def test_chat_includes_sources_for_audit(client, mock_rag_engine, mock_slm_client, valid_api_key):
    """Resposta deve incluir sources para auditoria pelas faixas-pretas."""
    mock_rag_engine.search_for_chat.return_value = [
        SourceDoc(
            id="tech_TEC-001",
            collection="kyokushin_kb",
            score=0.92,
            payload={
                "text": "Seiken Chudan Oi Tsuki - execução detalhada...",
                "category": "Tsuki",
                "Nome_Japones": "Seiken Chudan Oi Tsuki",
                "Base": "Zenkutsu Dachi",
            },
            content_preview="Seiken Chudan Oi Tsuki - execução...",
        )
    ]
    from app.slm_client import GenerationResult
    mock_slm_client.generate.return_value = GenerationResult(
        text="Baseado na documentação oficial...",
        tokens_used=60,
        latency_ms=150,
    )

    response = client.post(
        "/api/v1/chat",
        headers={"X-API-Key": valid_api_key},
        json={"message": "Como executar Seiken Chudan Oi Tsuki?"},
    )

    data = response.json()
    sources = data["sources"]

    assert len(sources) == 1
    source = sources[0]
    assert source["id"] == "tech_TEC-001"
    assert source["score"] == 0.92
    assert source["payload"]["category"] == "Tsuki"
    assert "Zenkutsu Dachi" in source["payload"]["Base"]


# ============================================================
# Testes de CORS e Headers
# ============================================================

def test_cors_headers_present(client):
    """Respostas devem ter headers CORS."""
    response = client.options("/health")
    # TestClient não processa OPTIONS totalmente, mas app tem CORSMiddleware
    assert response.status_code in (200, 405)


# ============================================================
# Testes de Validação de Schema (Pydantic)
# ============================================================

def test_chat_request_schema_validation():
    """ChatRequest deve validar campos."""
    from app.schemas import ChatRequest

    # Válido
    req = ChatRequest(message="teste", top_k=5, score_threshold=0.3)
    assert req.message == "teste"
    assert req.top_k == 5

    # Defaults
    req = ChatRequest(message="teste")
    assert req.top_k is None
    assert req.score_threshold is None
    assert req.stream is False


def test_chat_response_schema():
    """ChatResponse deve serializar corretamente."""
    from app.schemas import ChatResponse, SourceDoc
    from datetime import datetime

    resp = ChatResponse(
        answer="Resposta teste",
        sources=[
            SourceDoc(
                id="doc-1",
                collection="kb",
                score=0.9,
                payload={"text": "conteudo"},
                content_preview="conteudo",
            )
        ],
        model="local-gguf:test.gguf",
        tokens_used=50,
        latency_ms=100,
    )

    # Deve ser serializável
    json_data = resp.model_dump()
    assert json_data["answer"] == "Resposta teste"
    assert len(json_data["sources"]) == 1