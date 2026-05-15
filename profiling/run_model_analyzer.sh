#!/bin/bash

set -e

echo "=== Model Analyzer for AdaptiveLUT Model ==="

echo "Checking if Triton server is running..."
docker ps | grep adaptive_lut_triton > /dev/null
if [ $? -eq 0 ]; then
    echo "✓ Triton server is running"
else
    echo "✗ Triton server is not running"
    echo "Please start the server first using: docker-compose up -d"
    exit 1
fi

echo ""
echo "Starting SDK container for model analysis..."
docker-compose up -d triton-sdk
sleep 10

echo ""
echo "Installing model analyzer in SDK container..."
docker exec adaptive_lut_sdk bash -c "
  pip3 install --no-cache-dir triton-model-analyzer[tensorflow]~=4.8.0.76 || \
  pip3 install --no-cache-dir triton-model-analyzer
"

echo ""
echo "Setting up test images..."
docker exec adaptive_lut_sdk mkdir -p /workspace/images
docker cp ../images/. adaptive_lut_sdk:/workspace/images/

docker exec adaptive_lut_sdk mkdir -p /workspace/model_analyzer_results

docker cp profiling/model_analyzer_config.yml adaptive_lut_sdk:/workspace/

echo ""
echo "=== Running Model Analyzer ==="

docker exec adaptive_lut_sdk model-analyzer \
    --config /workspace/model_analyzer_config.yml \
    --triton-launch-mode=docker \
    --submodel-count 1

echo ""
echo "=== Model Analyzer Complete ==="

echo ""
echo "Checking for analysis results..."
docker exec adaptive_lut_sdk ls -la /workspace/model_analyzer_results/

echo ""
echo "Copying results back to host..."
docker cp adaptive_lut_sdk:/workspace/model_analyzer_results/. ./profiling/results/

echo ""
echo "=== Analysis Complete ==="
echo "Results saved in ./profiling/results/"
echo ""
echo "Key metrics to analyze:"
echo "- Throughput (requests per second)"
echo "- Latency (p50, p90, p99)"
echo "- Optimal batch size"
echo "- Optimal instance group configuration"