FROM python:3.11-slim

ENV PYTHONDONTWRITEBYTECODE=1 \
    PYTHONUNBUFFERED=1 \
    PORT=5001 \
    FLASK_DEBUG=0

WORKDIR /app

RUN apt-get update && apt-get install -y --no-install-recommends \
    libglib2.0-0 \
    libgomp1 \
    && rm -rf /var/lib/apt/lists/*

COPY requirements.txt .

RUN pip install --no-cache-dir torch torchvision --index-url https://download.pytorch.org/whl/cpu && \
    grep -vE '^(torch|torchvision|opencv-python)([><=!~[:space:]]|$)' requirements.txt > /tmp/requirements-docker.txt && \
    pip install --no-cache-dir -r /tmp/requirements-docker.txt gunicorn && \
    pip uninstall -y opencv-python || true && \
    pip install --no-cache-dir --force-reinstall "opencv-python-headless>=4.8.0" && \
    rm -f /tmp/requirements-docker.txt

COPY config/ ./config/

RUN useradd --create-home --shell /bin/bash appuser && \
    mkdir -p /app/config/data /app/config/logs /app/config/uploads && \
    chown -R appuser:appuser /app

USER appuser

RUN python -c "import easyocr; easyocr.Reader(['en'], gpu=False)"

EXPOSE 5001

HEALTHCHECK --interval=30s --timeout=10s --start-period=60s --retries=3 \
    CMD python -c "import os, urllib.request; port = os.environ.get('PORT', '5001'); urllib.request.urlopen(f'http://127.0.0.1:{port}/health', timeout=5)" || exit 1

CMD ["sh", "-c", "exec gunicorn --bind 0.0.0.0:${PORT:-5001} --workers 1 --timeout 180 --chdir /app/config web.app:app"]
