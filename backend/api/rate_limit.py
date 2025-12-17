"""Rate limiting middleware."""
import time
from collections import defaultdict
from typing import Dict

from fastapi import Request, HTTPException
from starlette.middleware.base import BaseHTTPMiddleware

from backend.shared.config import config
from backend.shared.logging import setup_logging

logger = setup_logging(__name__)


class RateLimitMiddleware(BaseHTTPMiddleware):
    """Rate limiting middleware."""

    def __init__(self, app, *, requests_per_minute: int = None):
        """Initialize rate limiter.

        Args:
            app: FastAPI app (passed by FastAPI automatically)
            requests_per_minute: Requests per minute limit
        """
        super().__init__(app)
        self.requests_per_minute = requests_per_minute or config.rate_limit_per_minute
        self.requests: Dict[str, list] = defaultdict(list)

    async def dispatch(self, request: Request, call_next):
        """Process request with rate limiting.

        Args:
            request: FastAPI request
            call_next: Next middleware/handler

        Returns:
            Response

        Raises:
            HTTPException: If rate limit exceeded
        """
        # Get token from Authorization header
        token = None
        auth_header = request.headers.get("Authorization", "")
        if auth_header.startswith("Bearer "):
            token = auth_header[7:]

        # Use token or IP as key
        key = token or request.client.host if request.client else "unknown"

        # Clean old requests (older than 1 minute)
        now = time.time()
        self.requests[key] = [
            ts for ts in self.requests[key]
            if now - ts < 60.0
        ]

        # Check rate limit
        if len(self.requests[key]) >= self.requests_per_minute:
            logger.warning(f"Rate limit exceeded for {key[:10]}...")
            raise HTTPException(
                status_code=429,
                detail=f"Rate limit exceeded: {self.requests_per_minute} requests per minute"
            )

        # Record request
        self.requests[key].append(now)

        # Process request
        response = await call_next(request)
        return response

