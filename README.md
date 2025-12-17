# Fake Image Detector Platform

Production-ready multimodal fake-content detection platform with ML and analytical signal analysis.

## Quick Start

### Prerequisites
- Docker Desktop running
- 8GB+ RAM recommended

### Start the System

```bash
./start.sh
```

This will:
1. Create required directories
2. Build Docker images
3. Initialize registry (download datasets, train models)
4. Start all services

**First run**: 15-40 minutes (building images + initialization)  
**Subsequent runs**: Use `./start_quick.sh` for faster startup

### Access

- **Frontend**: http://localhost:3000
- **API**: http://localhost:8000
- **API Docs**: http://localhost:8000/docs

## Usage

### Upload and Analyze Image

1. Open http://localhost:3000
2. Click "Select Image"
3. Choose an image file
4. Click "Analyze Image"
5. View results with per-signal breakdown

### API Usage

```bash
# Single image analysis
curl -X POST http://localhost:8000/v1/evidence \
  -H "Authorization: Bearer default-token-change-in-production" \
  -F "image=@your_image.jpg"

# Batch analysis
curl -X POST http://localhost:8000/v1/evidence/batch \
  -H "Authorization: Bearer default-token-change-in-production" \
  -F "images=@image1.jpg" \
  -F "images=@image2.jpg"
```

## Architecture

### Services
- **api-service**: REST API (port 8000)
- **frontend**: Flutter web UI (port 3000)
- **core-engine**: Analysis engine
- **drift-service**: Drift detection monitoring
- **training-service**: Model training (on demand)
- **init-service**: Initialization (runs once)

### Signals
1. **Noise & Sensor**: Detects PRNU inconsistencies and noise patterns
2. **Frequency-domain**: Analyzes FFT/DCT spectra for artifacts
3. **Resampling**: Detects resampling and interpolation artifacts
4. **Physics**: Checks illumination and physics consistency

### Features
- Hybrid ML/Analytical detection
- ONNX model inference
- Model versioning and registry
- Drift detection
- Audit logging
- Batch processing
- Rate limiting
- Token authentication

## Development

### Run Tests
```bash
./test_system.sh
```

### View Logs
```bash
docker-compose logs -f
```

### Stop Services
```bash
docker-compose down
```

### Reset Everything
```bash
docker-compose down -v
rm -rf volumes/*
./start.sh
```

## Configuration

### Environment Variables
- `API_TOKEN`: API authentication token (default: `default-token-change-in-production`)
- `FORENSIC_RATE_LIMIT_PER_MINUTE`: Rate limit (default: 100)

Set in `.env` file or `docker-compose.yml`

## Troubleshooting

### Services Won't Start
1. Check Docker is running: `docker ps`
2. Check logs: `docker-compose logs`
3. Rebuild: `docker-compose build --no-cache`

### Port Already in Use
Modify ports in `docker-compose.yml`:
```yaml
ports:
  - "3001:80"  # Frontend
  - "8001:8000"  # API
```

### Models Not Found
The system automatically:
1. Downloads pretrained models (if available)
2. Trains new models (if pretrained unavailable)
3. Falls back to analytical methods (if training fails)

All signals work even without ML models.

## License

MIT License - see LICENSE file
