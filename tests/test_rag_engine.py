# tests/test_rag_engine.py
"""Testes unitários para o motor RAG híbrido (Qdrant + FastEmbed)."""
from __future__ import annotations

import pytest
from unittest.mock import AsyncMock, MagicMock, patch

from app.rag_engine import RAGEngine, SearchResult
from app.schemas import SourceDoc
from etl.sheet_mapper import ColumnMap, row_to_document


# ============================================================
# Fixtures
# ============================================================

@pytest.fixture
def mock_settings():
    """Mock das configurações."""
    with patch("app.rag_engine.get_settings") as mock:
        settings = MagicMock()
        settings.qdrant_url = "http://localhost:6333"
        settings.qdrant_collection = "test_kb"
        settings.embedding_model = "intfloat/multilingual-e5-small"
        settings.sparse_model = "Qdrant/bm25"
        settings.rag_top_k = 5
        settings.rag_score_threshold = 0.3
        settings.rag_hybrid_alpha = 0.5
        mock.return_value = settings
        yield settings


@pytest.fixture
def mock_qdrant_client():
    """Mock do cliente Qdrant assíncrono."""
    with patch("app.rag_engine.AsyncQdrantClient") as mock_class:
        client = AsyncMock()
        mock_class.return_value = client
        yield client


@pytest.fixture
def mock_dense_embedder():
    """Mock do embedder denso (FastEmbed)."""
    with patch("app.rag_engine.TextEmbedding") as mock_class:
        embedder = MagicMock()
        # embed() retorna generator, convertemos para list
        embedder.embed.return_value = [[0.1] * 384]  # 384 dims
        mock_class.return_value = embedder
        yield embedder


@pytest.fixture
def mock_sparse_embedder():
    """Mock do embedder esparso (BM25)."""
    with patch("app.rag_engine.SparseTextEmbedding") as mock_class:
        embedder = MagicMock()
        sparse_vec = MagicMock()
        sparse_vec.as_object.return_value = {"indices": [1, 5, 10], "values": [0.8, 0.6, 0.4]}
        embedder.embed.return_value = [sparse_vec]
        mock_class.return_value = embedder
        yield embedder


@pytest.fixture
async def rag_engine(mock_settings, mock_qdrant_client, mock_dense_embedder, mock_sparse_embedder):
    """Instância do RAGEngine com mocks."""
    engine = RAGEngine()
    await engine.initialize()
    yield engine
    await engine.close()


# ============================================================
# Testes de Inicialização
# ============================================================

@pytest.mark.asyncio
async def test_initialize_creates_collection_if_not_exists(
    mock_settings, mock_qdrant_client, mock_dense_embedder, mock_sparse_embedder
):
    """Deve criar coleção se não existir."""
    mock_qdrant_client.collection_exists.return_value = False

    engine = RAGEngine()
    await engine.initialize()

    mock_qdrant_client.create_collection.assert_called_once()
    call_args = mock_qdrant_client.create_collection.call_args
    assert call_args.kwargs["collection_name"] == "test_kb"
    assert "dense" in call_args.kwargs["vectors_config"]
    assert "sparse" in call_args.kwargs["sparse_vectors_config"]
    await engine.close()


@pytest.mark.asyncio
async def test_initialize_skips_creation_if_exists(
    mock_settings, mock_qdrant_client, mock_dense_embedder, mock_sparse_embedder
):
    """Não deve recriar coleção se já existir."""
    mock_qdrant_client.collection_exists.return_value = True

    engine = RAGEngine()
    await engine.initialize()

    mock_qdrant_client.create_collection.assert_not_called()
    await engine.close()


# ============================================================
# Testes de Busca Híbrida
# ============================================================

@pytest.mark.asyncio
async def test_hybrid_search_calls_qdrant_with_correct_params(rag_engine, mock_qdrant_client):
    """Busca híbrida deve chamar Qdrant com prefetch dense + sparse + fusion RRF."""
    # Mock do resultado
    mock_point = MagicMock()
    mock_point.id = "test-001"
    mock_point.score = 0.85
    mock_point.payload = {"text": "Seiken Chudan Oi Tsuki", "category": "Tsuki"}

    mock_result = MagicMock()
    mock_result.points = [mock_point]
    mock_qdrant_client.query_points.return_value = mock_result

    results = await rag_engine.hybrid_search("soco reto medio")

    assert len(results) == 1
    assert results[0].id == "test-001"
    assert results[0].score == 0.85

    # Verifica parâmetros da query
    call_args = mock_qdrant_client.query_points.call_args
    assert call_args.kwargs["collection_name"] == "test_kb"
    assert len(call_args.kwargs["prefetch"]) == 2  # dense + sparse
    assert call_args.kwargs["query"].fusion == "RRF"  # Reciprocal Rank Fusion
    assert call_args.kwargs["limit"] == 5


@pytest.mark.asyncio
async def test_hybrid_search_respects_top_k_and_threshold(rag_engine, mock_qdrant_client):
    """Busca deve respeitar top_k e score_threshold customizados."""
    mock_qdrant_client.query_points.return_value = MagicMock(points=[])

    await rag_engine.hybrid_search("teste", top_k=10, score_threshold=0.5)

    call_args = mock_qdrant_client.query_points.call_args
    assert call_args.kwargs["limit"] == 10
    assert call_args.kwargs["score_threshold"] == 0.5


@pytest.mark.asyncio
async def test_search_for_chat_converts_to_source_doc(rag_engine, mock_qdrant_client):
    """search_for_chat deve converter resultados para SourceDoc."""
    mock_point = MagicMock()
    mock_point.id = "techniques_TEC-001"
    mock_point.score = 0.92
    mock_point.payload = {
        "text": "Seiken Chudan Oi Tsuki - soco reto medio",
        "category": "Tsuki",
        "source": "Techniques",
    }
    mock_qdrant_client.query_points.return_value = MagicMock(points=[mock_point])

    sources = await rag_engine.search_for_chat("soco reto")

    assert len(sources) == 1
    assert isinstance(sources[0], SourceDoc)
    assert sources[0].id == "techniques_TEC-001"
    assert sources[0].score == 0.92
    assert "Tsuki" in sources[0].payload.get("category", "")


# ============================================================
# Testes de Indexação (Upsert)
# ============================================================

@pytest.mark.asyncio
async def test_upsert_documents_batches_and_embeds(rag_engine, mock_qdrant_client, mock_dense_embedder, mock_sparse_embedder):
    """Upsert deve processar em batches e gerar embeddings dense + sparse."""
    documents = [
        {"id": "doc-1", "text": "Técnica 1", "metadata": {"category": "Tsuki"}},
        {"id": "doc-2", "text": "Técnica 2", "metadata": {"category": "Uke"}},
    ]

    count = await rag_engine.upsert_documents(documents, batch_size=2)

    assert count == 2
    mock_qdrant_client.upsert.assert_called_once()

    # Verifica se embedders foram chamados
    mock_dense_embedder.embed.assert_called()
    mock_sparse_embedder.embed.assert_called()

    # Verifica estrutura dos pontos
    call_args = mock_qdrant_client.upsert.call_args
    points = call_args.kwargs["points"]
    assert len(points) == 2
    for point in points:
        assert "dense" in point.vector
        assert "sparse" in point.vector
        assert point.payload["text"] in ["Técnica 1", "Técnica 2"]


# ============================================================
# Testes de Health Check
# ============================================================

@pytest.mark.asyncio
async def test_health_check_returns_status(rag_engine, mock_qdrant_client):
    """Health check deve retornar status de conexão e coleção."""
    mock_qdrant_client.get_collections.return_value = MagicMock(
        collections=[MagicMock(name="test_kb")]
    )

    health = await rag_engine.health_check()

    assert health["qdrant_connected"] is True
    assert health["collection_exists"] is True
    assert health["dense_model"] == "intfloat/multilingual-e5-small"
    assert health["sparse_model"] == "Qdrant/bm25"


# ============================================================
# Testes do Sheet Mapper (row_to_document)
# ============================================================

def test_row_to_document_filters_only_aprovado():
    """Apenas linhas com status='Aprovado' viram documento."""
    column_map = ColumnMap(
        id_column="ID",
        status_column="Status",
        text_column="Descricao",
        metadata_columns=["Categoria"],
    )

    # Linha aprovada
    row_aprovado = {"ID": "001", "Status": "Aprovado", "Descricao": "Texto", "Categoria": "Tsuki"}
    doc = row_to_document(row_aprovado, column_map, "Techniques")
    assert doc is not None
    assert doc["id"] == "techniques_001"

    # Linha rejeitada
    row_rejeitado = {"ID": "002", "Status": "Rejeitado", "Descricao": "Texto", "Categoria": "Tsuki"}
    doc = row_to_document(row_rejeitado, column_map, "Techniques")
    assert doc is None

    # Linha pendente
    row_pendente = {"ID": "003", "Status": "Pendente", "Descricao": "Texto", "Categoria": "Tsuki"}
    doc = row_to_document(row_pendente, column_map, "Techniques")
    assert doc is None


def test_row_to_document_case_insensitive_status():
    """Status deve ser case-insensitive."""
    column_map = ColumnMap(
        id_column="ID",
        status_column="Status",
        text_column="Descricao",
    )

    for status in ["Aprovado", "APROVADO", "aprovado", "ApRoVaDo"]:
        row = {"ID": "001", "Status": status, "Descricao": "Texto"}
        doc = row_to_document(row, column_map, "Test")
        assert doc is not None, f"Falhou para status: {status}"


def test_row_to_document_includes_metadata():
    """Metadata deve incluir colunas configuradas."""
    column_map = ColumnMap(
        id_column="ID",
        status_column="Status",
        text_column="Descricao",
        metadata_columns=["Nome_Japones", "Base", "Nivel"],
        category_column="Categoria",
        source_column="Fonte",
    )

    row = {
        "ID": "001",
        "Status": "Aprovado",
        "Descricao": "Soco reto",
        "Nome_Japones": "Seiken Chudan Oi Tsuki",
        "Base": "Zenkutsu Dachi",
        "Nivel": "Kihon",
        "Categoria": "Tsuki",
        "Fonte": "Syllabus Oficial",
    }

    doc = row_to_document(row, column_map, "Techniques")

    assert doc is not None
    meta = doc["metadata"]
    assert meta["Nome_Japones"] == "Seiken Chudan Oi Tsuki"
    assert meta["Base"] == "Zenkutsu Dachi"
    assert meta["Nivel"] == "Kihon"
    assert meta["category"] == "Tsuki"
    assert meta["source_detail"] == "Syllabus Oficial"


def test_row_to_document_splits_semicolon_lists():
    """Valores com ; devem virar lista."""
    column_map = ColumnMap(
        id_column="ID",
        status_column="Status",
        text_column="Descricao",
        metadata_columns=["Tecnicas_Incluidas"],
    )

    row = {
        "ID": "001",
        "Status": "Aprovado",
        "Descricao": "Sequencia",
        "Tecnicas_Incluidas": "Tsuki; Uke; Geri; Dachi",
    }

    doc = row_to_document(row, column_map, "IdoGeiko")
    assert doc["metadata"]["Tecnicas_Incluidas"] == ["Tsuki", "Uke", "Geri", "Dachi"]


def test_row_to_document_raises_on_missing_required():
    """Deve falhar se colunas obrigatórias ausentes."""
    column_map = ColumnMap(
        id_column="ID",
        status_column="Status",
        text_column="Descricao",
    )

    row = {"ID": "001", "Status": "Aprovado"}  # Descricao faltando
    with pytest.raises(ValueError, match="Coluna obrigatória ausente"):
        row_to_document(row, column_map, "Test")