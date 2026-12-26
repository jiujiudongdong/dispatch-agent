FROM python:3.12-slim
ENV PYTHONUNBUFFERED=1 PYTHONDONTWRITEBYTECODE=1 PIP_NO_CACHE_DIR=1
RUN apt-get update && apt-get install -y --no-install-recommends libgl1 libglib2.0-0 && rm -rf /var/lib/apt/lists/*
WORKDIR /app
COPY pyproject.toml README.md LICENSE ./
COPY requirements ./requirements
COPY agentkit ./agentkit
COPY app ./app
COPY api ./api
COPY scripts ./scripts
COPY examples ./examples
COPY docs ./docs
COPY demo ./demo
COPY retrieval-lab ./retrieval-lab
RUN python -m pip install -c requirements/constraints-py312.txt ".[ocr]" \
    && useradd --create-home --uid 10001 agent \
    && mkdir -p /app/data \
    && chown -R agent:agent /app/data
USER agent
ENV SQLITE_PATH=/app/data/app.db OCR_ENGINE=rapidocr
EXPOSE 8012
HEALTHCHECK --interval=10s --timeout=3s --start-period=30s --retries=5 CMD ["python", "-c", "import urllib.request; urllib.request.urlopen('http://127.0.0.1:8012/healthz',timeout=2)"]
CMD ["python", "-m", "uvicorn", "api.main:app", "--host", "0.0.0.0", "--port", "8012", "--no-proxy-headers"]
