# app/config.py
"""Configurações centralizadas via Pydantic Settings (.env)."""
from functools import lru_cache
from pathlib import Path
from pydantic import Field
from pydantic_settings import BaseSettings, SettingsConfigDict


class Settings(BaseSettings):
    """Configurações da aplicação carregadas do .env."""

    model_config = SettingsConfigDict(
        env_file=".env",
        env_file_encoding="utf-8",
        case_sensitive=False,
        extra="ignore",
    )

    # --- API / Segurança ---
    api_host: str = Field(default="0.0.0.0", alias="API_HOST")
    api_port: int = Field(default=8000, alias="API_PORT")
    api_key: str = Field(default="dev-secret-change-in-production", alias="API_KEY")
    environment: str = Field(default="development", alias="ENVIRONMENT")

    # --- Qdrant ---
    qdrant_host: str = Field(default="qdrant", alias="QDRANT_HOST")
    qdrant_port: int = Field(default=6333, alias="QDRANT_PORT")
    qdrant_collection: str = Field(default="kyokushin_kb", alias="QDRANT_COLLECTION")

    # --- Embeddings (FastEmbed) ---
    embedding_model: str = Field(default="intfloat/multilingual-e5-small", alias="EMBEDDING_MODEL")
    sparse_model: str = Field(default="Qdrant/bm25", alias="SPARSE_MODEL")

    # --- SLM Local (llama-cpp-python) ---
    model_path: Path = Field(default=Path("/models/qwen2.5-3b-instruct-q4_k_m.gguf"), alias="MODEL_PATH")
    model_n_ctx: int = Field(default=4096, alias="MODEL_N_CTX")
    model_n_threads: int = Field(default=4, alias="MODEL_N_THREADS")
    model_n_gpu_layers: int = Field(default=0, alias="MODEL_N_GPU_LAYERS")
    model_temperature: float = Field(default=0.1, alias="MODEL_TEMPERATURE")
    model_top_p: float = Field(default=0.9, alias="MODEL_TOP_P")
    model_max_tokens: int = Field(default=1024, alias="MODEL_MAX_TOKENS")

    # --- Google Sheets (ETL) ---
    google_service_account_path: Path = Field(
        default=Path("/app/credentials.json"), alias="GOOGLE_SERVICE_ACCOUNT_PATH"
    )
    google_sheets_id: str = Field(default="", alias="GOOGLE_SHEETS_ID")
    sheet_name_techniques: str = Field(default="Techniques", alias="SHEET_NAME_TECHNIQUES")
    sheet_name_rules: str = Field(default="Rules", alias="SHEET_NAME_RULES")
    sheet_name_ido_geiko: str = Field(default="IdoGeiko", alias="SHEET_NAME_IDO_GEIKO")

    # --- RAG Engine ---
    rag_top_k: int = Field(default=5, alias="RAG_TOP_K")
    rag_score_threshold: float = Field(default=0.3, alias="RAG_SCORE_THRESHOLD")
    rag_hybrid_alpha: float = Field(default=0.5, alias="RAG_HYBRID_ALPHA")

    # --- Streamlit Frontend ---
    streamlit_port: int = Field(default=8501, alias="STREAMLIT_PORT")
    expo_public_api_url: str = Field(default="http://localhost:8000", alias="EXPO_PUBLIC_API_URL")

    @property
    def qdrant_url(self) -> str:
        """URL completa do Qdrant para o client."""
        return f"http://{self.qdrant_host}:{self.qdrant_port}"

    @property
    def is_production(self) -> bool:
        """Verifica se está em ambiente de produção."""
        return self.environment.lower() == "production"


@lru_cache
def get_settings() -> Settings:
    """Retorna instância singleton de Settings (cacheado)."""
    return Settings()