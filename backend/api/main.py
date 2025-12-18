"""FastAPI main application."""
from fastapi import FastAPI
from fastapi.middleware.cors import CORSMiddleware

from backend.api.rate_limit import RateLimitMiddleware
from backend.api.routes.evidence import router as evidence_router
from backend.api.routes.drift import router as drift_router
from backend.shared.config import config
from backend.shared.logging import setup_logging

logger = setup_logging(__name__)

app = FastAPI(
    title="Fake Image Detection API",
    version=config.engine_version,
    description="Production-ready fake content detection platform"
)

# CORS middleware
app.add_middleware(
    CORSMiddleware,
    allow_origins=["*"],  # Configure appropriately for production
    allow_credentials=True,
    allow_methods=["*"],
    allow_headers=["*"],
)

# Rate limiting middleware
app.add_middleware(RateLimitMiddleware)

# Include routers
app.include_router(evidence_router)
app.include_router(drift_router)


@app.get("/health")
async def health_check():
    """Health check endpoint."""
    return {"status": "healthy", "version": config.engine_version}


@app.get("/")
async def root():
    """Root endpoint."""
    return {
        "service": "Fake Image Detection API",
        "version": config.engine_version,
        "docs": "/docs"
    }

