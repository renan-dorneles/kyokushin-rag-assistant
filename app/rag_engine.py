# app/rag_engine.py
"""Motor RAG Híbrido: Qdrant (dense + sparse BM25) + FastEmbed."""
from __future__ import annotations

import logging
from contextlib import asynccontextmanager
from dataclasses import dataclass
from typing import Any

from fastembed import SparseTextEmbedding, TextEmbedding
from qdrant_client import AsyncQdrantClient, models
from qdrant_client.models import Distance, VectorParams, SparseVectorParams, SparseIndexParams

from app.config import get_settings
from app.schemas import SourceDoc

logger = logging.getLogger(__name__)


@dataclass(slots=True)
class SearchResult:
    """Resultado bruto de busca híbrida."""
    id: str
    score: float
    payload: dict[str, Any]
    vector: list[float] | None = None


class RAGEngine:
    """
    Motor de busca híbrida (dense + sparse BM25) com Qdrant + FastEmbed.

    - Dense: intfloat/multilingual-e5-small (multilingue, bom para pt/ja)
    - Sparse: Qdrant/bm25 (busca lexical exata para termos japoneses/Romaji)
    - Combinação: Qdrant Hybrid Query (alpha configurável)
    """

    def __init__(self) -> None:
        self.settings = get_settings()
        self._client: AsyncQdrantClient | None = None
        self._dense_embedder: TextEmbedding | None = None
        self._sparse_embedder: SparseTextEmbedding | None = None
        self._collection_initialized = False

    async def initialize(self) -> None:
        """Inicializa cliente Qdrant, embedders e garante coleção."""
        if self._client is not None:
            return

        # Cliente Qdrant assíncrono
        self._client = AsyncQdrantClient(
            url=self.settings.qdrant_url,
            timeout=30.0,
        )

        # Embedders FastEmbed (CPU, ONNX Runtime)
        self._dense_embedder = TextEmbedding(model_name=self.settings.embedding_model)
        self._sparse_embedder = SparseTextEmbedding(model_name=self.settings.sparse_model)

        # Garante coleção com configuração híbrida
        await self._ensure_collection()
        self._collection_initialized = True
        logger.info("RAGEngine inicializado: collection=%s", self.settings.qdrant_collection)

    async def _ensure_collection(self) -> None:
        """Cria coleção com vetores dense + sparse se não existir."""
        assert self._client is not None

        exists = await self._client.collection_exists(self.settings.qdrant_collection)
        if exists:
            return

        # Obtém dimensão do modelo dense
        dense_dim = 384  # intfloat/multilingual-e5-small = 384 dims

        await self._client.create_collection(
            collection_name=self.settings.qdrant_collection,
            vectors_config={
                "dense": VectorParams(size=dense_dim, distance=Distance.COSINE)
            },
            sparse_vectors_config={
                "sparse": SparseVectorParams(index=SparseIndexParams(on_disk=False))
            },
            # Otimizações para busca híbrida
            optimizers_config=models.OptimizersConfigDiff(
                default_segment_number=2,
                indexing_threshold=10000,
            ),
        )
        logger.info("Coleção criada: %s", self.settings.qdrant_collection)

    async def close(self) -> None:
        """Fecha conexões."""
        if self._client:
            await self._client.close()
            self._client = None

    # ------------------------------------------------------------
    # Indexação (usado pelo ETL)
    # ------------------------------------------------------------
    async def upsert_documents(
        self,
        documents: list[dict[str, Any]],
        batch_size: int = 64,
    ) -> int:
        """
        Faz upsert de documentos na coleção.

        Args:
            documents: Lista de dicts com keys: id, text, metadata (payload)
            batch_size: Tamanho do batch para embedding + upsert

        Returns:
            Número de documentos upsertados
        """
        assert self._client and self._dense_embedder and self._sparse_embedder

        total_upserted = 0

        for i in range(0, len(documents), batch_size):
            batch = documents[i : i + batch_size]

            texts = [doc["text"] for doc in batch]
            ids = [doc["id"] for doc in batch]
            payloads = [doc.get("metadata", {}) for doc in batch]

            # Gera embeddings dense + sparse
            dense_vectors = list(self._dense_embedder.embed(texts))
            sparse_vectors = list(self._sparse_embedder.embed(texts))

            # Prepara pontos para upsert
            points = []
            for idx, (doc_id, dense_vec, sparse_vec, payload) in enumerate(
                zip(ids, dense_vectors, sparse_vectors, payloads, strict=False)
            ):
                points.append(
                    models.PointStruct(
                        id=doc_id,
                        vector={
                            "dense": dense_vec.tolist(),
                            "sparse": sparse_vec.as_object(),
                        },
                        payload={**payload, "text": texts[idx]},
                    )
                )

            await self._client.upsert(
                collection_name=self.settings.qdrant_collection,
                points=points,
                wait=True,
            )
            total_upserted += len(points)
            logger.debug("Upserted batch %d-%d (%d docs)", i, i + len(batch), len(points))

        logger.info("Total upserted: %d", total_upserted)
        return total_upserted

    async def delete_documents(self, ids: list[str]) -> int:
        """Remove documentos por ID (usado no ETL para remover não-aprovados)."""
        assert self._client
        result = await self._client.delete(
            collection_name=self.settings.qdrant_collection,
            points_selector=models.PointIdsList(points=ids),
            wait=True,
        )
        logger.info("Deleted %d documents", len(ids))
        return len(ids)

    # ------------------------------------------------------------
    # Busca Híbrida (usado pela API)
    # ------------------------------------------------------------
    async def hybrid_search(
        self,
        query: str,
        top_k: int | None = None,
        score_threshold: float | None = None,
    ) -> list[SearchResult]:
        """
        Executa busca híbrida (dense + sparse BM25) no Qdrant.

        Args:
            query: Texto da consulta do usuário
            top_k: Número de resultados (padrão: settings.rag_top_k)
            score_threshold: Threshold mínimo de score (padrão: settings.rag_score_threshold)

        Returns:
            Lista de SearchResult ordenada por score decrescente
        """
        assert self._client and self._dense_embedder and self._sparse_embedder

        top_k = top_k or self.settings.rag_top_k
        score_threshold = score_threshold or self.settings.rag_score_threshold
        alpha = self.settings.rag_hybrid_alpha  # 0.5 = peso igual dense/sparse

        # Embeddings da query
        dense_query = list(self._dense_embedder.embed([query]))[0]
        sparse_query = list(self._sparse_embedder.embed([query]))[0]

        # Busca híbrida nativa do Qdrant (uma única query)
        results = await self._client.query_points(
            collection_name=self.settings.qdrant_collection,
            prefetch=[
                models.Prefetch(
                    query=dense_query.tolist(),
                    using="dense",
                    limit=top_k * 3,  # over-fetch para fusão
                ),
                models.Prefetch(
                    query=sparse_query.as_object(),
                    using="sparse",
                    limit=top_k * 3,
                ),
            ],
            query=models.FusionQuery(fusion=models.Fusion.RRF),  # Reciprocal Rank Fusion
            limit=top_k,
            with_payload=True,
            score_threshold=score_threshold,
        )

        return [
            SearchResult(
                id=str(point.id),
                score=point.score,
                payload=point.payload or {},
            )
            for point in results.points
        ]

    # ------------------------------------------------------------
    # Helpers para API
    # ------------------------------------------------------------
    async def search_for_chat(
        self,
        query: str,
        top_k: int | None = None,
        score_threshold: float | None = None,
    ) -> list[SourceDoc]:
        """Busca e converte para SourceDoc (schema da API)."""
        results = await self.hybrid_search(query, top_k, score_threshold)
        return [
            SourceDoc(
                id=r.id,
                collection=self.settings.qdrant_collection,
                score=r.score,
                payload=r.payload,
                content_preview=(r.payload.get("text", "")[:500] + "...")
                if len(r.payload.get("text", "")) > 500
                else r.payload.get("text", ""),
            )
            for r in results
        ]

    async def health_check(self) -> dict[str, Any]:
        """Verifica saúde do Qdrant e embedders."""
        try:
            assert self._client
            collections = await self._client.get_collections()
            collection_exists = any(
                c.name == self.settings.qdrant_collection for c in collections.collections
            )
            return {
                "qdrant_connected": True,
                "collection_exists": collection_exists,
                "dense_model": self.settings.embedding_model,
                "sparse_model": self.settings.sparse_model,
            }
        except Exception as e:
            logger.error("Health check failed: %s", e)
            return {
                "qdrant_connected": False,
                "error": str(e),
            }


# Singleton global para uso na aplicação
_rag_engine: RAGEngine | None = None


async def get_rag_engine() -> RAGEngine:
    """Dependency FastAPI para obter instância inicializada do RAGEngine."""
    global _rag_engine
    if _rag_engine is None:
        _rag_engine = RAGEngine()
        await _rag_engine.initialize()
    return _rag_engine


@asynccontextmanager
async def rag_engine_lifespan():
    """Context manager para lifespan da aplicação (startup/shutdown)."""
    engine = await get_rag_engine()
    try:
        yield engine
    finally:
        await engine.close()
        global _rag_engine
        _rag_engine = None