# frontend/streamlit_app.py
"""Interface Streamlit para validação técnica por faixas-pretas.

Consome a API FastAPI via HTTP, exibe resposta do SLM + documentos fonte recuperados (auditoria).
"""

import os
import time
import requests
import streamlit as st
from typing import Any


# Configuração da página
st.set_page_config(
    page_title="Kyokushin RAG Assistant",
    page_icon="🥋",
    layout="wide",
    initial_sidebar_state="expanded",
)

# CSS customizado
st.markdown("""
<style>
    .main-header { font-size: 1.8rem; font-weight: 700; color: #1f2937; margin-bottom: 0.5rem; }
    .sub-header { font-size: 1rem; color: #6b7280; margin-bottom: 1.5rem; }
    .source-card { background: #f9fafb; border: 1px solid #e5e7eb; border-radius: 8px; padding: 1rem; margin: 0.5rem 0; }
    .source-score { font-weight: 600; color: #059669; }
    .source-category { display: inline-block; background: #dbeafe; color: #1e40af; padding: 0.2rem 0.6rem; border-radius: 999px; font-size: 0.75rem; font-weight: 500; margin-right: 0.5rem; }
    .answer-box { background: #f0fdf4; border: 1px solid #bbf7d0; border-radius: 8px; padding: 1.25rem; margin-top: 1rem; }
    .metric-card { background: white; border: 1px solid #e5e7eb; border-radius: 8px; padding: 1rem; text-align: center; }
    .stButton>button { background: #1f2937; color: white; border-radius: 6px; padding: 0.5rem 1.5rem; font-weight: 500; }
    .stButton>button:hover { background: #374151; }
</style>
""", unsafe_allow_html=True)


# ============================================================
# Configuração
# ============================================================
API_URL = os.getenv("EXPO_PUBLIC_API_URL", "http://localhost:8000")
API_KEY = os.getenv("API_KEY", "dev-secret-change-in-production")

HEADERS = {
    "X-API-Key": API_KEY,
    "Content-Type": "application/json",
}


# ============================================================
# Funções auxiliares
# ============================================================
def call_chat_api(message: str, top_k: int = 5, score_threshold: float = 0.3) -> dict[str, Any] | None:
    """Chama endpoint /api/v1/chat."""
    try:
        response = requests.post(
            f"{API_URL}/api/v1/chat",
            headers=HEADERS,
            json={"message": message, "top_k": top_k, "score_threshold": score_threshold},
            timeout=60,
        )
        response.raise_for_status()
        return response.json()
    except requests.exceptions.ConnectionError:
        st.error(f"❌ Não foi possível conectar à API em `{API_URL}`. Verifique se o container `api` está rodando.")
        return None
    except requests.exceptions.HTTPError as e:
        if e.response.status_code == 401:
            st.error("❌ API Key inválida. Verifique a variável `API_KEY` no .env")
        else:
            st.error(f"❌ Erro HTTP {e.response.status_code}: {e.response.text}")
        return None
    except requests.exceptions.Timeout:
        st.error("⏱️ Timeout na requisição (60s). O modelo pode estar carregando na primeira execução.")
        return None
    except Exception as e:
        st.error(f"❌ Erro inesperado: {e}")
        return None


def check_api_health() -> dict[str, Any] | None:
    """Verifica health da API."""
    try:
        response = requests.get(f"{API_URL}/health", timeout=10)
        response.raise_for_status()
        return response.json()
    except Exception:
        return None


def format_sources(sources: list[dict]) -> None:
    """Renderiza cards de fontes recuperadas."""
    if not sources:
        st.info("Nenhum documento recuperado para esta consulta.")
        return

    st.markdown("### 📚 Fontes Recuperadas (Auditoria)")
    for i, src in enumerate(sources, 1):
        with st.container():
            st.markdown(f"""
            <div class="source-card">
                <div style="display: flex; justify-content: space-between; align-items: center; margin-bottom: 0.5rem;">
                    <span class="source-category">{src.get('payload', {}).get('category', 'geral')}</span>
                    <span class="source-score">Score: {src.get('score', 0):.3f}</span>
                </div>
                <div style="font-size: 0.85rem; color: #4b5563; font-family: monospace;">
                    ID: {src.get('id', 'N/A')} | Coleção: {src.get('collection', 'N/A')}
                </div>
                <div style="margin-top: 0.5rem; white-space: pre-wrap; font-size: 0.9rem;">
                    {src.get('content_preview', 'Sem prévia')}
                </div>
            </div>
            """, unsafe_allow_html=True)


# ============================================================
# Sidebar
# ============================================================
with st.sidebar:
    st.markdown("## ⚙️ Configurações")

    # Health check
    health = check_api_health()
    if health:
        status_color = {"healthy": "🟢", "degraded": "🟡", "unhealthy": "🔴"}.get(health.get("status"), "⚪")
        st.markdown(f"**Status API:** {status_color} {health.get('status', 'unknown').upper()}")
        st.caption(f"Qdrant: {'✅' if health.get('qdrant_connected') else '❌'} | Modelo: {'✅' if health.get('model_loaded') else '❌'}")
    else:
        st.markdown("**Status API:** 🔴 OFFLINE")
        st.caption("Verifique se os containers estão rodando")

    st.divider()

    # Parâmetros de busca
    st.markdown("### 🔍 Parâmetros RAG")
    top_k = st.slider("Top-K resultados", 1, 20, 5)
    score_threshold = st.slider("Score threshold", 0.0, 1.0, 0.3, 0.05)

    st.divider()

    # Exemplos rápidos
    st.markdown("### 💡 Exemplos de Perguntas")
    examples = [
        "Como executar o Ido Geiko 1?",
        "O que é Seiken Chudan Oi Tsuki?",
        "Quais as regras de pontuação (Ippon/Waza-ari)?",
        "Diferença entre Mae Geri Keage e Kekomi?",
        "Como fazer Gedan Barai correto?",
        "O que constitui Hansoku no Kyokushin?",
        "Descreva a base Zenkutsu Dachi",
        "Qual a duração de um shiai?",
    ]
    for ex in examples:
        if st.button(ex, key=f"ex_{ex}", use_container_width=True):
            st.session_state["user_input"] = ex


# ============================================================
# Interface Principal
# ============================================================
st.markdown('<div class="main-header">🥋 Kyokushin RAG Assistant</div>', unsafe_allow_html=True)
st.markdown('<div class="sub-header">Assistente técnico especialista em Karatê Kyokushin — RAG Híbrido + SLM Local</div>', unsafe_allow_html=True)

# Input do usuário
user_input = st.text_area(
    "Sua pergunta técnica:",
    value=st.session_state.get("user_input", ""),
    placeholder="Ex: Como executar o Ido Geiko Sono Ichi? Quais os critérios para Ippon? Diferença entre Keage e Kekomi?",
    height=100,
    key="user_input",
)

col1, col2, col3 = st.columns([1, 1, 4])
with col1:
    ask_button = st.button("🔍 Perguntar", type="primary", use_container_width=True)
with col2:
    clear_button = st.button("🗑️ Limpar", use_container_width=True)

if clear_button:
    st.session_state["user_input"] = ""
    st.rerun()

# Processa pergunta
if ask_button and user_input.strip():
    with st.spinner("Buscando na base de conhecimento e gerando resposta..."):
        start = time.perf_counter()
        result = call_chat_api(user_input.strip(), top_k=top_k, score_threshold=score_threshold)
        elapsed = time.perf_counter() - start

    if result:
        # Métricas
        st.markdown("---")
        m1, m2, m3, m4 = st.columns(4)
        with m1:
            st.markdown(f'<div class="metric-card"><div style="font-size: 1.5rem; font-weight: 700; color: #059669;">{elapsed:.2f}s</div><div style="font-size: 0.75rem; color: #6b7280;">Latência Total</div></div>', unsafe_allow_html=True)
        with m2:
            st.markdown(f'<div class="metric-card"><div style="font-size: 1.5rem; font-weight: 700; color: #2563eb;">{result.get("latency_ms", 0)}ms</div><div style="font-size: 0.75rem; color: #6b7280;">Latência API</div></div>', unsafe_allow_html=True)
        with m3:
            st.markdown(f'<div class="metric-card"><div style="font-size: 1.5rem; font-weight: 700; color: #7c3aed;">{result.get("tokens_used", "N/A")}</div><div style="font-size: 0.75rem; color: #6b7280;">Tokens</div></div>', unsafe_allow_html=True)
        with m4:
            st.markdown(f'<div class="metric-card"><div style="font-size: 1.5rem; font-weight: 700; color: #ea580c;">{len(result.get("sources", []))}</div><div style="font-size: 0.75rem; color: #6b7280;">Fontes</div></div>', unsafe_allow_html=True)

        # Resposta
        st.markdown("### 💬 Resposta do Instrutor")
        st.markdown(f'<div class="answer-box">{result.get("answer", "Sem resposta")}</div>', unsafe_allow_html=True)

        # Fontes (auditoria)
        st.markdown("---")
        format_sources(result.get("sources", []))

elif ask_button and not user_input.strip():
    st.warning("⚠️ Digite uma pergunta antes de enviar.")


# ============================================================
# Footer
# ============================================================
st.markdown("---")
st.caption("""
**Kyokushin RAG Assistant v0.1.0** — Protótipo para validação técnica por faixas-pretas.
Base de conhecimento governada via Google Sheets (status='Aprovado') • Busca híbrida Qdrant (dense + sparse BM25) • SLM Local GGUF (llama.cpp)
""")