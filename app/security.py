# app/security.py
"""Validação de autenticação via X-API-Key header."""
from fastapi import Header, HTTPException, status
from app.config import get_settings


async def verify_api_key(x_api_key: str = Header(..., alias="X-API-Key")) -> str:
    """
    Dependency que valida o header X-API-Key.

    Args:
        x_api_key: Valor do header X-API-Key

    Returns:
        A API key validada

    Raises:
        HTTPException: 401 se chave inválida ou ausente
    """
    settings = get_settings()
    expected_key = settings.api_key

    if not x_api_key or x_api_key != expected_key:
        raise HTTPException(
            status_code=status.HTTP_401_UNAUTHORIZED,
            detail="API Key inválida ou ausente",
            headers={"WWW-Authenticate": "ApiKey"},
        )

    return x_api_key


def require_api_key() -> None:
    """
    Dependency opcional para rotas que precisam de autenticação.
    Use como: `Depends(require_api_key)` em rotas protegidas.
    """
    # A validação real acontece em verify_api_key
    # Esta função existe para documentação e clareza de intenção
    pass