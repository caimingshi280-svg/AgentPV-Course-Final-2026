# Edge inference service (Component 2 / 6).
# Stack: ONNX Runtime (CPU only) + FastAPI.
FROM python:3.11-slim

ENV PYTHONDONTWRITEBYTECODE=1 \
    PYTHONUNBUFFERED=1 \
    PIP_NO_CACHE_DIR=1

WORKDIR /app

COPY requirements ./requirements
RUN pip install -r requirements/http-runtime.txt numpy==2.3.5 onnx==1.21.0 onnxruntime==1.26.0 \
 && pip check

COPY api ./api
COPY configs ./configs
COPY inference ./inference
COPY quantization ./quantization
COPY simulation ./simulation
COPY utils ./utils

EXPOSE 8000

CMD ["uvicorn", "api.edge_service:app", "--host", "0.0.0.0", "--port", "8000"]
