import os
import sys
import time
import json
import logging
import numpy as np
import torch
import cv2
from pathlib import Path

try:
    import triton_python_backend_utils as pb_utils
except ImportError:
    class pb_utils:
        class Tensor:
            def __init__(self, name, data):
                self.name = name
                self.data = data
        class InferenceResponse:
            def __init__(self, output_tensors=None, error=None):
                self.output_tensors = output_tensors
                self.error = error
        class TritonError(Exception):
            pass

logging.basicConfig(level=logging.INFO)
logger = logging.getLogger(__name__)

MODEL_DIR = Path(__file__).parent
sys.path.insert(0, str(MODEL_DIR))

try:
    from adaptive_lut_model import AdaptiveLUT
except ImportError:
    logger.error(f"Could not import AdaptiveLUT from {MODEL_DIR}")
    raise


class TritonPythonModel:
    def initialize(self, args):
        model_config = json.loads(args['model_config'])
        self.input_name = model_config['input'][0]['name']
        self.output_name = model_config['output'][0]['name']

        self.device = torch.device('cuda' if torch.cuda.is_available() else 'cpu')
        logger.info(f"Using device: {self.device}")

        self.model = AdaptiveLUT(lut_size=33, feature_dim=256, n_params=32)
        model_weights_path = str(MODEL_DIR / "model.pth")

        if not os.path.exists(model_weights_path):
            raise FileNotFoundError(f"Model weights not found at {model_weights_path}")

        checkpoint = torch.load(model_weights_path, map_location=self.device)
        self.model.load_state_dict(checkpoint['model_state_dict'])
        self.model.eval()
        self.model.to(self.device)

        logger.info("Model loaded successfully")

        self.total_processing_time = 0.0
        self.active_count = 0

        try:
            self.total_processing_time_metric = pb_utils.MetricFamily(
                "total_processing_time",
                "Total processing time for all inference requests (seconds)",
                "counter"
            )

            self.active_requests_metric = pb_utils.MetricFamily(
                "active_requests",
                "Current number of active inference requests",
                "gauge"
            )

            self.total_processing_time_metric.increment(0.0)
            self.active_requests_metric.set(0)

            logger.info("Custom metrics initialized successfully")
        except Exception as e:
            logger.warning(f"Could not initialize custom metrics: {e}")
            self.total_processing_time_metric = None
            self.active_requests_metric = None

    def execute(self, requests):
        logger.info(f"Processing {len(requests)} requests")

        self.active_count += len(requests)
        if self.active_requests_metric:
            try:
                self.active_requests_metric.set(self.active_count)
            except:
                pass

        responses = []

        for request in requests:
            try:
                start_time = time.time()

                input_tensor = pb_utils.get_input_tensor_by_name(request, self.input_name)
                input_array = input_tensor.as_numpy()

                if len(input_array.shape) == 4:
                    if input_array.shape[0] == 1:
                        input_array = input_array.squeeze(0)

                if len(input_array.shape) == 3 and input_array.shape[0] != 3:
                    input_array = np.transpose(input_array, (2, 0, 1))

                if input_array.max() > 1.0:
                    input_array = input_array / 255.0

                input_tensor = torch.from_numpy(input_array).float().unsqueeze(0)
                input_tensor = input_tensor.to(self.device)

                with torch.no_grad():
                    output_tensor = self.model(input_tensor)

                output_array = output_tensor.squeeze(0).cpu().numpy()
                output_array = np.clip(output_array, 0.0, 1.0)

                output_tensor = pb_utils.Tensor(
                    self.output_name,
                    output_array.astype(np.float32)
                )

                inference_response = pb_utils.InferenceResponse(
                    output_tensors=[output_tensor]
                )

                processing_time = time.time() - start_time
                self.total_processing_time += processing_time

                if self.total_processing_time_metric:
                    try:
                        self.total_processing_time_metric.increment(processing_time)
                    except:
                        pass

                responses.append(inference_response)
                logger.info(f"Request processed in {processing_time:.4f} seconds")

            except Exception as e:
                logger.error(f"Error processing request: {e}")
                error_response = pb_utils.InferenceResponse(
                    error=pb_utils.TritonError(f"Processing error: {str(e)}")
                )
                responses.append(error_response)

        self.active_count -= len(requests)
        if self.active_requests_metric:
            try:
                self.active_requests_metric.set(max(0, self.active_count))
            except:
                pass

        return responses

    def finalize(self):
        logger.info("Finalizing model")
        logger.info(f"Total processing time: {self.total_processing_time:.2f} seconds")
        if hasattr(self, 'model'):
            del self.model
        logger.info("Model finalized")