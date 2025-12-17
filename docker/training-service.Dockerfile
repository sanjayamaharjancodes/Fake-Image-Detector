FROM python:3.11-slim

WORKDIR /app

# Install system dependencies
RUN apt-get update && apt-get install -y \
    git \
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

# Install dependencies (includes PyTorch, TensorFlow for training)
RUN poetry config virtualenvs.create false && \
    poetry install --only=main --no-interaction --no-root

# Copy application code
COPY backend/ ./backend/
COPY scripts/ ./scripts/

# Make scripts executable
RUN chmod +x ./scripts/*.sh ./scripts/*.py

# Training service runs on demand
CMD ["python3", "-m", "backend.cli.forensic_train"]

