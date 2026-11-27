FROM python:3.11-slim

WORKDIR /app

RUN apt-get update && apt-get install -y --no-install-recommends gcc curl \
    && rm -rf /var/lib/apt/lists/*

# Python dependencies (layer-cached before code), at the exact versions the tests pass with
COPY requirements.txt constraints.txt ./
RUN pip install --no-cache-dir -r requirements.txt -c constraints.txt

COPY . .

# Run as an unprivileged user; it may write only its own data folder (geo database cache).
RUN useradd --system --uid 10001 --home /app search \
    && mkdir -p /app/data && chown -R search /app/data
USER search

# Never print variable values in tracebacks, whatever entry point runs (service, CLI, workers).
ENV LOGURU_DIAGNOSE=False PYTHONDONTWRITEBYTECODE=1 PYTHONUNBUFFERED=1

EXPOSE 8003
HEALTHCHECK --interval=15s --timeout=5s --start-period=60s --retries=10 \
    CMD curl -fsS http://localhost:8003/health || exit 1
# No --proxy-headers: client addresses are read by netutil.client_ip from the one header the
# operator trusts (TRUSTED_PROXY_HEADER), never from whatever a client sends.
CMD ["uvicorn", "main:app", "--host", "0.0.0.0", "--port", "8003", "--workers", "1", "--no-proxy-headers"]
