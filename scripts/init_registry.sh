#!/bin/bash
# Fully automated initialization script

set +e  # Don't exit on error - use fallbacks

echo "Starting registry initialization..."

# Create registry structure
mkdir -p /opt/forensic-models/image/{noise,frequency,resampling,physics}/v1.0.0
mkdir -p /opt/forensic-drift
mkdir -p /opt/forensic-audit
mkdir -p /opt/forensic-datasets

# Download datasets (with fallbacks)
echo "Downloading datasets..."
python3 /app/scripts/download_datasets.py || echo "Dataset download had issues, continuing..."

# Train models for each signal
SIGNALS=("noise" "frequency" "resampling" "physics")

for signal in "${SIGNALS[@]}"; do
    echo "Training $signal model..."
    
    # Find dataset for this signal
    DATASET_PATH=""
    case $signal in
        noise)
            DATASET_PATH="/opt/forensic-datasets/dresden/fallback"
            ;;
        frequency)
            DATASET_PATH="/opt/forensic-datasets/casia/fallback"
            ;;
        resampling)
            # Use any dataset for resampling (will generate synthetic)
            DATASET_PATH="/opt/forensic-datasets/faceforensics/fallback"
            ;;
        physics)
            # Use any dataset for physics (will generate synthetic)
            DATASET_PATH="/opt/forensic-datasets/faceforensics/fallback"
            ;;
    esac
    
    if [ -d "$DATASET_PATH" ] && [ -d "$DATASET_PATH/real" ] && [ -d "$DATASET_PATH/fake" ]; then
        python3 -c "
import sys
sys.path.insert(0, '/app')
from backend.training.train import train_model
from pathlib import Path
try:
    success = train_model(Path('$DATASET_PATH'), '$signal', 'v1.0.0', epochs=5)
    if not success:
        raise Exception('Training returned False')
except Exception as e:
    print(f'Training error: {e}')
    sys.exit(1)
"
        # Check if PyTorch model exists (training succeeded even if ONNX export failed)
        if [ -f "/opt/forensic-models/image/$signal/v1.0.0/model.pth" ]; then
            echo "✅ PyTorch model saved for $signal"
            # Remove analytical_only marker if it exists
            rm -f /opt/forensic-models/image/$signal/v1.0.0/analytical_only.json
        else
            echo "Training $signal failed, marking as analytical-only"
            mkdir -p /opt/forensic-models/image/$signal/v1.0.0
            echo '{"analytical_only": true}' > /opt/forensic-models/image/$signal/v1.0.0/analytical_only.json
        fi
    else
        echo "Dataset not found for $signal, will use analytical fallback"
        # Mark as analytical-only
        mkdir -p /opt/forensic-models/image/$signal/v1.0.0
        echo '{"analytical_only": true}' > /opt/forensic-models/image/$signal/v1.0.0/analytical_only.json
    fi
done

# Initialize drift database with seed data
echo "Initializing drift database..."
python3 -c "
import sys
sys.path.insert(0, '/app')
try:
    from backend.drift.storage import DriftStorage
    storage = DriftStorage()
    storage.close()
    print('✅ Drift database initialized')
except Exception as e:
    print(f'⚠️  Drift database init warning: {e}')
" || echo "Drift database init had issues, continuing..."

# Create symlinks
for signal in "${SIGNALS[@]}"; do
    if [ -d "/opt/forensic-models/image/$signal/v1.0.0" ]; then
        ln -sfn v1.0.0 /opt/forensic-models/image/$signal/active
    fi
done

# Run end-to-end test
echo "Running end-to-end test..."
python3 -c "
import sys
sys.path.insert(0, '/app')
from backend.core_engine.signals import NoiseSignal, FrequencySignal, ResamplingSignal, PhysicsSignal
from backend.core_engine.aggregator import ScoreAggregator
import numpy as np

# Test each signal
signals = {
    'noise': NoiseSignal(),
    'frequency': FrequencySignal(),
    'resampling': ResamplingSignal(),
    'physics': PhysicsSignal()
}

# Create test image
test_image = np.random.randint(0, 255, (224, 224, 3), dtype=np.uint8)

# Test all signals
results = {}
for name, signal in signals.items():
    try:
        result = signal.analyze(test_image)
        results[name] = result
        print(f'✅ {name}: score={result.score:.2f}, method={result.method}')
    except Exception as e:
        print(f'❌ {name} failed: {e}')
        sys.exit(1)

# Test aggregator
aggregator = ScoreAggregator()
try:
    aggregated = aggregator.aggregate(results)
    print(f'✅ Aggregator: fake_score={aggregated.fake_score:.2f}, risk={aggregated.risk_level.value}')
except Exception as e:
    print(f'❌ Aggregator failed: {e}')
    sys.exit(1)

print('✅ All tests passed!')
" || {
    echo "End-to-end test failed"
    exit 1
}

# Create registry ready file
touch /opt/forensic-models/.registry_ready
echo "Registry initialization complete!"

