# Serving image: CPU onnxruntime, NO torch.
FROM python:3.11-slim

ENV PYTHONDONTWRITEBYTECODE=1 PYTHONUNBUFFERED=1 PIP_NO_CACHE_DIR=1
WORKDIR /srv

COPY requirements-serve.txt .
RUN pip install -r requirements-serve.txt

# code + small data files the normalizer needs
COPY config.yaml .
COPY src/ src/
COPY app/ app/
COPY data/spelling_map.json data/lexicon.txt data/
# trained models (not in git; build after running the pipeline). .dockerignore keeps out everything the
# server does not need (PyTorch checkpoint, fp32 ONNX, predictions). Without muril-onnx-int8 the API runs SVM-only.
COPY models/ models/

RUN useradd --create-home appuser
USER appuser

EXPOSE 8000
HEALTHCHECK --interval=30s --timeout=5s --start-period=60s --retries=3 \
  CMD python -c "import urllib.request,sys; sys.exit(0 if urllib.request.urlopen('http://localhost:8000/health').status == 200 else 1)"

CMD ["uvicorn", "app.main:app", "--host", "0.0.0.0", "--port", "8000"]
