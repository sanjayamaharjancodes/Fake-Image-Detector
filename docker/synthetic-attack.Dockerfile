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

# Install dependencies (OpenCV, Pillow, NumPy)
RUN poetry config virtualenvs.create false && \
    poetry install --only=main --no-interaction --no-root

# Copy application code
COPY backend/ ./backend/

# Synthetic attack service runs on demand
CMD ["python3", "-c", "print('Synthetic attack service ready')"]

