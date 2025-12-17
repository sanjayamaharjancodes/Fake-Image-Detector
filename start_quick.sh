#!/bin/bash
# Quick start - skip initialization if already done

set -e

echo "=========================================="
echo "Fake Image Detector - Quick Start"
echo "=========================================="
echo ""

# Check if registry is already initialized
if [ -f "volumes/forensic-models/.registry_ready" ]; then
    echo "✅ Registry already initialized, skipping init step"
    echo ""
    echo "Starting services..."
    docker-compose up -d api-service core-engine drift-service frontend
    echo ""
    echo "✅ Services started!"
    echo ""
    echo "Frontend:  http://localhost:3000"
    echo "API:       http://localhost:8000"
else
    echo "Registry not initialized. Running full startup..."
    echo ""
    ./start.sh
fi

