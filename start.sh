#!/bin/bash
# Complete startup script for Fake Image Detector Platform

set -e

echo "=========================================="
echo "Fake Image Detector Platform - Startup"
echo "=========================================="
echo ""

# Create required directories
echo "1. Creating volume directories..."
mkdir -p volumes/forensic-models
mkdir -p volumes/forensic-audit
mkdir -p volumes/forensic-drift
mkdir -p volumes/forensic-datasets
echo "✅ Directories created"
echo ""

# Build all images
echo "2. Building Docker images..."
echo "   This may take several minutes on first run..."
docker-compose build
echo "✅ Images built"
echo ""

# Start init service (downloads datasets, trains models, initializes registry)
echo "3. Starting initialization service..."
echo "   This will:"
echo "   - Download datasets (with fallbacks)"
echo "   - Train models if pretrained unavailable"
echo "   - Initialize the registry"
echo "   - Run end-to-end tests"
echo "   (This may take 10-30 minutes depending on your system)"
echo ""
docker-compose up init-service || echo "⚠️  Initialization had issues, but continuing..."
echo ""

# Start all services
echo "4. Starting all services..."
docker-compose up -d api-service core-engine drift-service frontend
echo "✅ Services started"
echo ""

# Wait for services to be ready
echo "5. Waiting for services to be ready..."
sleep 5

# Check service health
echo "6. Checking service health..."
if docker-compose ps | grep -q "Up"; then
    echo "✅ Services are running"
else
    echo "⚠️  Some services may not be running"
fi
echo ""

# Display service URLs
echo "=========================================="
echo "Services are ready!"
echo "=========================================="
echo ""
echo "Frontend:  http://localhost:3000"
echo "API:       http://localhost:8000"
echo "API Docs:  http://localhost:8000/docs"
echo ""
echo "To view logs:"
echo "  docker-compose logs -f"
echo ""
echo "To stop services:"
echo "  docker-compose down"
echo ""
echo "To test the API:"
echo "  curl -X POST http://localhost:8000/v1/evidence \\"
echo "    -H 'Authorization: Bearer default-token-change-in-production' \\"
echo "    -F 'image=@test_image.jpg'"
echo ""

