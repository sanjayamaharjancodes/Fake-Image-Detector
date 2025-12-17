FROM python:3.11-slim

WORKDIR /app

# Install system dependencies
RUN apt-get update && apt-get install -y \
    curl \
    libgl1 \
    libglib2.0-0 \
    libsm6 \
    libxext6 \
    libxrender-dev \
    libgomp1 \
    && rm -rf /var/lib/apt/lists/*

# Install Poetry
RUN pip install poetry

# Copy dependency files
COPY pyproject.toml poetry.lock* ./

# Install dependencies (ONNX Runtime only, NO PyTorch)
RUN poetry config virtualenvs.create false && \
    poetry install --only=main --no-interaction --no-root

# Copy application code
COPY backend/ ./backend/
COPY scripts/wait-for-registry.sh ./scripts/

# Make wait script executable
RUN chmod +x ./scripts/wait-for-registry.sh

# Wait for registry, then keep container running
# Core engine is used as a library by API service
CMD ["./scripts/wait-for-registry.sh", "tail", "-f", "/dev/null"]

