#!/bin/bash
# Quick system test script

set -e

echo "=== Testing Fake Image Detector System ==="

# Test 1: Docker build
echo "1. Testing Docker builds..."
docker-compose build --quiet init-service api-service 2>&1 | grep -E "(Step|ERROR|Successfully)" | tail -3

# Build test image first
docker build -f docker/api-service.Dockerfile -t test-api . > /dev/null 2>&1

# Test 2: Python imports
echo "2. Testing Python imports..."
docker run --rm -v "$(pwd)/volumes/forensic-models:/opt/forensic-models" \
    test-api \
    python3 -c "
import sys
sys.path.insert(0, '/app')
from backend.core_engine.signals import NoiseSignal, FrequencySignal, ResamplingSignal, PhysicsSignal
from backend.core_engine.aggregator import ScoreAggregator
from backend.core_engine.registry import ModelRegistry
print('✅ All imports successful')
" 2>&1 | grep "✅" || echo "❌ Import test failed"

# Test 3: Signal analysis
echo "3. Testing signal analysis..."
docker run --rm -v "$(pwd)/volumes/forensic-models:/opt/forensic-models" \
    test-api \
    python3 -c "
import sys
sys.path.insert(0, '/app')
from backend.core_engine.signals import NoiseSignal, FrequencySignal, ResamplingSignal, PhysicsSignal
import numpy as np

test_img = np.random.randint(0, 255, (224, 224, 3), dtype=np.uint8)
signals = {
    'noise': NoiseSignal(),
    'frequency': FrequencySignal(),
    'resampling': ResamplingSignal(),
    'physics': PhysicsSignal()
}

all_ok = True
for name, signal in signals.items():
    try:
        result = signal.analyze(test_img)
        if result.score >= 0 and result.score <= 100:
            print(f'✅ {name}: OK')
        else:
            print(f'❌ {name}: Invalid score')
            all_ok = False
    except Exception as e:
        print(f'❌ {name}: {e}')
        all_ok = False

if all_ok:
    print('✅ All signals working')
else:
    sys.exit(1)
" 2>&1 | grep -E "(✅|❌)"

# Test 4: Aggregator
echo "4. Testing aggregator..."
docker run --rm -v "$(pwd)/volumes/forensic-models:/opt/forensic-models" \
    test-api \
    python3 -c "
import sys
sys.path.insert(0, '/app')
from backend.core_engine.aggregator import ScoreAggregator
from backend.core_engine.models import SignalResult

aggregator = ScoreAggregator()
results = {
    'noise': SignalResult(score=60.0, confidence=0.8, method='analytical'),
    'frequency': SignalResult(score=55.0, confidence=0.75, method='analytical'),
    'resampling': SignalResult(score=50.0, confidence=0.7, method='analytical'),
    'physics': SignalResult(score=45.0, confidence=0.65, method='analytical'),
}

aggregated = aggregator.aggregate(results)
if 0 <= aggregated.fake_score <= 100:
    print(f'✅ Aggregator: fake_score={aggregated.fake_score:.2f}')
else:
    print(f'❌ Aggregator: Invalid score')
    sys.exit(1)
" 2>&1 | grep -E "(✅|❌)"

echo ""
echo "=== System Test Complete ==="

