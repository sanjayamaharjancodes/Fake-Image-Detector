"""Token-based authentication for API."""
from typing import Optional

from fastapi import HTTPException, Security
from fastapi.security import HTTPAuthorizationCredentials, HTTPBearer

from backend.shared.config import config
from backend.shared.logging import setup_logging

logger = setup_logging(__name__)

security = HTTPBearer()


def verify_token(credentials: HTTPAuthorizationCredentials = Security(security)) -> str:
    """Verify Bearer token.

    Args:
        credentials: HTTP authorization credentials

    Returns:
        Token string if valid

    Raises:
        HTTPException: If token is invalid
    """
    token = credentials.credentials

    if token != config.api_token:
        logger.warning(f"Invalid token attempt: {token[:10]}...")
        raise HTTPException(
            status_code=401,
            detail="Invalid authentication token"
        )

    return token

