# etl/sheet_mapper.py
"""Mapeamento configurável de abas/colunas do Google Sheets para documentos RAG.

Permite ajustar o schema sem mexer no código — apenas edite este arquivo
ou forneça um arquivo de configuração JSON/YAML externo.
"""

from __future__ import annotations

from dataclasses import dataclass, field
from typing import Any


@dataclass(slots=True, frozen=True)
class ColumnMap:
    """Mapeamento de colunas para uma aba específica."""
    # Coluna que identifica unicamente a linha (chave primária)
    id_column: str
    # Coluna de status (deve ser "Aprovado" para indexar)
    status_column: str
    # Coluna com o texto principal para embedding
    text_column: str
    # Colunas que viram metadata (payload no Qdrant)
    metadata_columns: list[str] = field(default_factory=list)
    # Coluna opcional de categoria (técnica, regra, ido_geiko, etc.)
    category_column: str | None = None
    # Coluna opcional de fonte/origem
    source_column: str | None = None


# ============================================================
# CONFIGURAÇÃO PADRÃO — AJUSTE CONFORME PLANILHA REAL
# ============================================================

# Mapeamento por nome da aba (case-insensitive)
SHEET_MAPPING: dict[str, ColumnMap] = {
    "techniques": ColumnMap(
        id_column="ID",
        status_column="Status",
        text_column="Descricao_Tecnica",
        metadata_columns=[
            "Nome_Japones",      # ex: "Seiken Chudan Oi Tsuki"
            "Nome_Portugues",    # ex: "Soco Reto Médio com Avanço"
            "Categoria",         # ex: "Tsuki", "Uke", "Geri", "Dachi"
            "Base",              # ex: "Zenkutsu Dachi", "Kiba Dachi"
            "Nivel",             # ex: "Kihon", "Intermediario", "Avancado"
            "Pontos_Atencao",    # observações técnicas
        ],
        category_column="Categoria",
        source_column="Fonte",
    ),
    "rules": ColumnMap(
        id_column="ID",
        status_column="Status",
        text_column="Descricao_Regra",
        metadata_columns=[
            "Categoria_Regra",   # ex: "Pontuacao", "Falta", "Area", "Tempo"
            "Subcategoria",      # ex: "Ippon", "Waza-ari", "Hansoku", "Jogai"
            "Detalhamento",      # texto completo da regra
            "Referencia_Oficial",# ex: "Regulamento WKF 2024 Art. 12"
        ],
        category_column="Categoria_Regra",
        source_column="Referencia_Oficial",
    ),
    "idogeiko": ColumnMap(
        id_column="ID",
        status_column="Status",
        text_column="Sequencia_Completa",
        metadata_columns=[
            "Numero_Ido",        # ex: 1, 2, 3... (Ido Geiko 1, 2, 3...)
            "Nome_Sequencia",    # ex: "Ido Geiko Sono Ichi"
            "Tecnicas_Incluidas",# lista de técnicas separadas por ;
            "Deslocamentos",     # ex: "Mae, Ushiro, Yori Ashi"
            "Finalidade",        # ex: "Kihon", "Combate", "Condicionamento"
            "Nivel",             # ex: "Basico", "Intermediario"
        ],
        category_column="Finalidade",
        source_column="Nome_Sequencia",
    ),
}


# ============================================================
# HELPERS
# ============================================================

def get_column_map(sheet_name: str) -> ColumnMap | None:
    """Obtém ColumnMap para uma aba (busca case-insensitive)."""
    normalized = sheet_name.strip().lower()
    for key, cmap in SHEET_MAPPING.items():
        if key.lower() == normalized:
            return cmap
    return None


def list_configured_sheets() -> list[str]:
    """Retorna nomes das abas configuradas."""
    return list(SHEET_MAPPING.keys())


def validate_row(row: dict[str, Any], column_map: ColumnMap) -> tuple[bool, str | None]:
    """
    Valida se uma linha tem os campos mínimos necessários.

    Returns:
        (is_valid, error_message)
    """
    required = [column_map.id_column, column_map.status_column, column_map.text_column]
    for col in required:
        if col not in row or row[col] is None or str(row[col]).strip() == "":
            return False, f"Coluna obrigatória ausente ou vazia: {col}"
    return True, None


def row_to_document(row: dict[str, Any], column_map: ColumnMap, sheet_name: str) -> dict[str, Any] | None:
    """
    Converte uma linha da planilha em documento para indexação no Qdrant.

    Returns:
        Dict com keys: id, text, metadata — ou None se status != "Aprovado"
    """
    # Filtro estrito: apenas status == "Aprovado"
    status_val = str(row.get(column_map.status_column, "")).strip()
    if status_val.lower() != "aprovado":
        return None

    # Validação
    valid, error = validate_row(row, column_map)
    if not valid:
        raise ValueError(f"Linha inválida na aba '{sheet_name}': {error}")

    # ID único (prefixado com nome da aba para evitar colisão)
    doc_id = f"{sheet_name.lower()}_{row[column_map.id_column]}"

    # Texto principal para embedding
    text = str(row[column_map.text_column]).strip()

    # Metadata (payload no Qdrant)
    metadata = {
        "source": sheet_name,
        "category": "geral",
        "row_id": str(row[column_map.id_column]),
    }

    # Adiciona colunas de metadata configuradas
    for col in column_map.metadata_columns:
        if col in row and row[col] is not None:
            val = row[col]
            # Converte listas separadas por ; em array
            if isinstance(val, str) and ";" in val:
                metadata[col] = [v.strip() for v in val.split(";") if v.strip()]
            else:
                metadata[col] = val

    # Categoria e fonte específicas
    if column_map.category_column and column_map.category_column in row:
        metadata["category"] = str(row[column_map.category_column]).strip()
    if column_map.source_column and column_map.source_column in row:
        metadata["source_detail"] = str(row[column_map.source_column]).strip()

    return {
        "id": doc_id,
        "text": text,
        "metadata": metadata,
    }