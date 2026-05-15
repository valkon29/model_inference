#!/usr/bin/env python3
import sys
import requests
import numpy as np
import cv2
from pathlib import Path

print("=== AdaptiveLUT Model Test ===")

response = requests.get("http://localhost:8000/v2/health/live")
if response.status_code != 200:
    print("Server health failed")
    sys.exit(1)

response = requests.get("http://localhost:8000/v2/models/adaptive_lut_model/ready")
if response.status_code != 200:
    print("Model not ready")
    sys.exit(1)

images_dir = Path(__file__).parent.parent / "images"
test_images = list(images_dir.glob("*.jpg"))

if not test_images:
    print("No test images found")
    sys.exit(1)

test_image_path = test_images[0]
print(f"Using: {test_image_path.name}")

img = cv2.imread(str(test_image_path))
img = cv2.cvtColor(img, cv2.COLOR_BGR2RGB)
img = cv2.resize(img, (256, 256))
img = img.astype(np.float32) / 255.0

img_chw = np.transpose(img, (2, 0, 1))

inference_request = {
    "inputs": [
        {
            "name": "input_image",
            "shape": [1, 3, 256, 256],
            "datatype": "FP32",
            "data": img_chw.flatten().tolist()
        }
    ],
    "outputs": [{"name": "output_image"}]
}

import time
start_time = time.time()

response = requests.post(
    "http://localhost:8000/v2/models/adaptive_lut_model/infer",
    json=inference_request
)

inference_time = time.time() - start_time

if response.status_code == 200:
    result = response.json()
    print(f"Inference successful in {inference_time:.4f}s")

    output_data = result["outputs"][0]["data"]
    output_array = np.array(output_data, dtype=np.float32)
    output_array = output_array.reshape(3, 256, 256).transpose(1, 2, 0)
    output_array = np.clip(output_array, 0, 1)

    output_img = (output_array * 255).astype(np.uint8)
    output_img = cv2.cvtColor(output_img, cv2.COLOR_RGB2BGR)

    output_path = Path(__file__).parent.parent / "test_results" / f"{test_image_path.stem}_output.jpg"
    cv2.imwrite(str(output_path), output_img)
    print(f"Output saved to: {output_path}")
    print(f"Performance: {1/inference_time:.1f} images/second")
else:
    print(f"Inference failed: {response.status_code}")
    sys.exit(1)

response = requests.get("http://localhost:8011/metrics")
if response.status_code == 200:
    metrics_text = response.text
    custom_metrics = [line for line in metrics_text.split('\n')
                     if 'total_processing_time' in line or 'active_requests' in line]

    if custom_metrics:
        print("Custom metrics:")
        for metric in custom_metrics[:3]:
            if metric.strip():
                print(f"  {metric.split()[0]}")

print("\n=== Test Complete ===")