#!/bin/bash
# Wait for registry to be ready

REGISTRY_READY_FILE="/opt/forensic-models/.registry_ready"
MAX_WAIT=1800  # 30 minutes
WAIT_INTERVAL=5

echo "Waiting for registry to be ready..."

elapsed=0
while [ ! -f "$REGISTRY_READY_FILE" ] && [ $elapsed -lt $MAX_WAIT ]; do
    sleep $WAIT_INTERVAL
    elapsed=$((elapsed + WAIT_INTERVAL))
    echo "Waiting... (${elapsed}s / ${MAX_WAIT}s)"
done

if [ ! -f "$REGISTRY_READY_FILE" ]; then
    echo "ERROR: Registry not ready after ${MAX_WAIT}s"
    exit 1
fi

echo "Registry is ready!"
exec "$@"

