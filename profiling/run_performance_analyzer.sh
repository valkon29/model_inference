#!/bin/bash

set -e

echo "=== Performance Analyzer for AdaptiveLUT Model ==="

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
echo "Starting SDK container for profiling..."
docker-compose run --rm triton-sdk &
sleep 5

echo ""
echo "=== Running Performance Analyzer ==="

echo "Testing with different concurrency levels..."
for concurrency in 1 2 4 8; do
    echo ""
    echo "Testing with concurrency: $concurrency"
    docker exec adaptive_lut_sdk perf_analyzer \
        -m adaptive_lut_model \
        -u localhost:8000 \
        -c $concurrency \
        --measurement-mode=average \
        --concurrency-range $concurrency:$concurrency \
        -b 8 \
        -i http
done

echo ""
echo "=== Testing with different batch sizes ==="
for batch_size in 1 2 4 8; do
    echo ""
    echo "Testing with batch size: $batch_size"
    docker exec adaptive_lut_sdk perf_analyzer \
        -m adaptive_lut_model \
        -u localhost:8000 \
        -b $batch_size \
        -c 1 \
        --measurement-mode=average \
        -i http
done

echo ""
echo "=== Running comprehensive performance analysis ==="
docker exec adaptive_lut_sdk perf_analyzer \
    -m adaptive_lut_model \
    -u localhost:8000 \
    --concurrency-range 1:8 \
    --batch-range 1:8 \
    --measurement-mode=average \
    -i http

echo ""
echo "=== Performance Analysis Complete ==="
echo "Check the output above for detailed metrics including:"
echo "- Throughput (infer/sec)"
echo "- Latency (ms)"
echo "- Server utilization"