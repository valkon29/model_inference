#!/usr/bin/env python3
import sys
import requests
import numpy as np
import cv2
from pathlib import Path

print("=== AdaptiveLUT Model Batch Processing ===")

response = requests.get("http://localhost:8000/v2/health/live")
if response.status_code != 200:
    print("Server health failed")
    sys.exit(1)

response = requests.get("http://localhost:8000/v2/models/adaptive_lut_model/ready")
if response.status_code != 200:
    print("Model not ready")
    sys.exit(1)

images_dir = Path(__file__).parent.parent / "images"
test_images = list(images_dir.glob("*.jpg")) + list(images_dir.glob("*.png"))

if not test_images:
    print("No test images found")
    sys.exit(1)

results_dir = Path(__file__).parent.parent / "test_results"
results_dir.mkdir(exist_ok=True)

print(f"Found {len(test_images)} images")
print(f"Results will be saved to: {results_dir}")

for test_image_path in test_images:
    print(f"Processing: {test_image_path.name}")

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
        print(f"  Inference successful in {inference_time:.4f}s")

        output_data = result["outputs"][0]["data"]
        output_array = np.array(output_data, dtype=np.float32)
        output_array = output_array.reshape(3, 256, 256).transpose(1, 2, 0)
        output_array = np.clip(output_array, 0, 1)

        output_img = (output_array * 255).astype(np.uint8)
        output_img = cv2.cvtColor(output_img, cv2.COLOR_RGB2BGR)

        output_path = results_dir / f"{test_image_path.stem}_output.jpg"
        cv2.imwrite(str(output_path), output_img)
        print(f"  Saved to: {output_path.name}")
    else:
        print(f"  Inference failed: {response.status_code}")

print(f"\n=== Processing Complete ===")
print(f"Processed {len(test_images)} images")
print(f"Results saved to: {results_dir}")