FROM nvcr.io/nvidia/tritonserver:23.12-py3

WORKDIR /workspace

RUN apt-get update && apt-get install -y \
    python3-dev \
    libglib2.0-0 \
    libsm6 \
    libxext6 \
    libxrender-dev \
    libgl1-mesa-glx \
    && rm -rf /var/lib/apt/lists/*

COPY model_repository /workspace/model_repository

RUN pip3 install --no-cache-dir \
    torch==2.0.1 \
    torchvision==0.15.2 \
    opencv-python==4.8.0.76 \
    numpy==1.24.3 \
    pillow==10.0.0

RUN mkdir -p /models

EXPOSE 8000 8001 8011

ENV PYTHONPATH=/workspace:$PYTHONPATH

CMD ["tritonserver", \
     "--model-repository=/workspace/model_repository", \
     "--http-port=8000", \
     "--grpc-port=8001", \
     "--metrics-port=8011", \
     "--log-verbose=1"]
