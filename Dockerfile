# ===========================================
# Kyokushin RAG Assistant — Dockerfile
# Multi-stage build compatível com ARM64 (Oracle Cloud) e AMD64
# ===========================================

# --- Stage 1: Builder (compila dependências nativas e baixa modelo) ---
FROM python:3.11-slim AS builder

# Instala dependências de build para llama-cpp-python (CMake, gcc, etc.)
RUN apt-get update && apt-get install -y --no-install-recommends \
    build-essential \
    cmake \
    curl \
    ca-certificates \
    && rm -rf /var/lib/apt/lists/*

# Define diretório de trabalho
WORKDIR /app

# Copia requirements e instala dependências Python (compila wheels)
COPY requirements.txt .
RUN pip install --no-cache-dir --upgrade pip setuptools wheel \
    && pip install --no-cache-dir -r requirements.txt

# Baixa modelo GGUF (padrão: Qwen2.5-3B-Instruct-Q4_K_M)
# Pode ser sobrescrito via --build-arg MODEL_URL
ARG MODEL_URL=https://huggingface.co/Qwen/Qwen2.5-3B-Instruct-GGUF/resolve/main/qwen2.5-3b-instruct-q4_k_m.gguf
ARG MODEL_FILENAME=qwen2.5-3b-instruct-q4_k_m.gguf

RUN mkdir -p /models \
    && curl -L --fail -o /models/${MODEL_FILENAME} "${MODEL_URL}" \
    && echo "Modelo baixado: /models/${MODEL_FILENAME}"


# --- Stage 2: Runtime (imagem final leve) ---
FROM python:3.11-slim AS runtime

# Instala apenas dependências de runtime necessárias
RUN apt-get update && apt-get install -y --no-install-recommends \
    libgomp1 \
    curl \
    ca-certificates \
    && rm -rf /var/lib/apt/lists/* \
    && useradd --no-create-home --uid 1000 --shell /bin/bash appuser

# Define diretório de trabalho
WORKDIR /app

# Copia dependências Python instaladas do builder
COPY --from=builder /usr/local/lib/python3.11/site-packages /usr/local/lib/python3.11/site-packages
COPY --from=builder /usr/local/bin /usr/local/bin

# Copia modelo GGUF
COPY --from=builder /models /models

# Copia código da aplicação
COPY --chown=appuser:appuser . .

# Cria diretórios necessários com permissões corretas
RUN mkdir -p /app/qdrant_storage /app/logs \
    && chown -R appuser:appuser /app /models

# Muda para usuário não-root
USER appuser

# Variáveis de ambiente padrão (podem ser sobrescritas no docker-compose/.env)
ENV PYTHONUNBUFFERED=1 \
    PYTHONDONTWRITEBYTECODE=1 \
    MODEL_PATH=/models/qwen2.5-3b-instruct-q4_k_m.gguf \
    QDRANT_HOST=qdrant \
    QDRANT_PORT=6333 \
    API_HOST=0.0.0.0 \
    API_PORT=8000

# Health check
HEALTHCHECK --interval=30s --timeout=10s --start-period=40s --retries=3 \
    CMD curl -f http://localhost:8000/health || exit 1

# Expõe porta da API
EXPOSE 8000

# Comando padrão (sobrescrito no docker-compose)
CMD ["uvicorn", "app.main:app", "--host", "0.0.0.0", "--port", "8000"]