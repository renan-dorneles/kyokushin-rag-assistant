# tests/test_etl.py
"""Testes unitários para o pipeline ETL (filtragem status='Aprovado', formatação)."""
from __future__ import annotations

import json
from pathlib import Path
from unittest.mock import AsyncMock, MagicMock, patch

import pytest

from etl.sheet_mapper import ColumnMap, get_column_map, row_to_document
from etl.sync_sheets import load_local_sample, process_sheet, run_pipeline


# ============================================================
# Fixtures
# ============================================================

@pytest.fixture
def sample_data_path(tmp_path: Path) -> Path:
    """Cria arquivo sample_data.json temporário para testes."""
    data = {
        "Techniques": [
            {"ID": "TEC-001", "Status": "Aprovado", "Descricao_Tecnica": "Soco reto", "Nome_Japones": "Seiken", "Categoria": "Tsuki"},
            {"ID": "TEC-002", "Status": "Pendente", "Descricao_Tecnica": "Chute novo", "Nome_Japones": "Geri", "Categoria": "Geri"},
            {"ID": "TEC-003", "Status": "Rejeitado", "Descricao_Tecnica": "Técnica inválida", "Nome_Japones": "Invalid", "Categoria": "Outro"},
        ],
        "Rules": [
            {"ID": "RUL-001", "Status": "Aprovado", "Descricao_Regra": "Regra Ippon", "Categoria_Regra": "Pontuacao"},
        ],
    }
    file_path = tmp_path / "sample_data.json"
    file_path.write_text(json.dumps(data, ensure_ascii=False), encoding="utf-8")
    return file_path


# ============================================================
# Testes de Carregamento Local
# ============================================================

def test_load_local_sample_loads_all_sheets(sample_data_path: Path):
    """Deve carregar todas as abas do JSON."""
    data = load_local_sample(sample_data_path)
    assert "Techniques" in data
    assert "Rules" in data
    assert len(data["Techniques"]) == 3
    assert len(data["Rules"]) == 1


def test_load_local_sample_raises_on_missing(tmp_path: Path):
    """Deve falhar se arquivo não existir."""
    with pytest.raises(FileNotFoundError):
        load_local_sample(tmp_path / "inexistente.json")


# ============================================================
# Testes de Processamento de Aba
# ============================================================

def test_process_sheet_filters_only_aprovado():
    """process_sheet deve retornar apenas linhas Aprovado."""
    column_map = ColumnMap(
        id_column="ID",
        status_column="Status",
        text_column="Descricao_Tecnica",
        metadata_columns=["Nome_Japones", "Categoria"],
        category_column="Categoria",
    )

    rows = [
        {"ID": "001", "Status": "Aprovado", "Descricao_Tecnica": "Tec 1", "Nome_Japones": "A", "Categoria": "Tsuki"},
        {"ID": "002", "Status": "Pendente", "Descricao_Tecnica": "Tec 2", "Nome_Japones": "B", "Categoria": "Uke"},
        {"ID": "003", "Status": "Rejeitado", "Descricao_Tecnica": "Tec 3", "Nome_Japones": "C", "Categoria": "Geri"},
        {"ID": "004", "Status": "Aprovado", "Descricao_Tecnica": "Tec 4", "Nome_Japones": "D", "Categoria": "Dachi"},
    ]

    documents, approved_ids = process_sheet("Techniques", rows, column_map)

    assert len(documents) == 2
    assert len(approved_ids) == 2
    assert all(d["metadata"]["category"] in ["Tsuki", "Dachi"] for d in documents)
    assert approved_ids == {"techniques_001", "techniques_004"}


def test_process_sheet_skips_invalid_rows():
    """Linhas com campos obrigatórios faltando devem ser ignoradas (log warning)."""
    column_map = ColumnMap(
        id_column="ID",
        status_column="Status",
        text_column="Descricao_Tecnica",
    )

    rows = [
        {"ID": "001", "Status": "Aprovado", "Descricao_Tecnica": "OK"},
        {"ID": "002", "Status": "Aprovado"},  # Descricao_Tecnica faltando
        {"Status": "Aprovado", "Descricao_Tecnica": "Sem ID"},
    ]

    documents, approved_ids = process_sheet("Techniques", rows, column_map)

    assert len(documents) == 1
    assert len(approved_ids) == 1


# ============================================================
# Testes do Pipeline Completo (Mockado)
# ============================================================

@pytest.mark.asyncio
async def test_run_pipeline_local_sample(sample_data_path: Path):
    """Pipeline deve processar sample local e chamar upsert no engine."""
    mock_engine = AsyncMock()
    mock_engine.upsert_documents.return_value = 2
    mock_engine.close = AsyncMock()

    with patch("etl.sync_sheets.RAGEngine", return_value=mock_engine):
        stats = await run_pipeline(
            mode="local-sample",
            sample_path=sample_data_path,
        )

    assert stats["total_rows_processed"] == 4  # 3 Techniques + 1 Rules
    assert stats["rows_approved"] == 2  # TEC-001 + RUL-001
    assert stats["rows_rejected"] == 2  # TEC-002 (Pendente) + TEC-003 (Rejeitado)
    assert stats["documents_upserted"] == 2
    assert len(stats["errors"]) == 0
    assert stats["duration_seconds"] > 0


@pytest.mark.asyncio
async def test_run_pipeline_handles_errors_gracefully(sample_data_path: Path):
    """Pipeline deve capturar erros do engine e retornar em stats.errors."""
    mock_engine = AsyncMock()
    mock_engine.upsert_documents.side_effect = Exception("Qdrant connection failed")
    mock_engine.close = AsyncMock()

    with patch("etl.sync_sheets.RAGEngine", return_value=mock_engine):
        stats = await run_pipeline(
            mode="local-sample",
            sample_path=sample_data_path,
        )

    assert len(stats["errors"]) == 1
    assert "Qdrant connection failed" in stats["errors"][0]


# ============================================================
# Testes de Mapeamento de Colunas
# ============================================================

def test_get_column_map_case_insensitive():
    """Busca de mapeamento deve ser case-insensitive."""
    for name in ["Techniques", "TECHNIQUES", "techniques", "TechNIQUES"]:
        cmap = get_column_map(name)
        assert cmap is not None
        assert cmap.id_column == "ID"


def test_list_configured_sheets_returns_expected():
    """Deve listar abas configuradas."""
    sheets = list_configured_sheets()
    assert "Techniques" in sheets
    assert "Rules" in sheets
    assert "IdoGeiko" in sheets
    assert len(sheets) == 3