# neura-media: self-hosted free media tier (faster-whisper + Tesseract + Florence-2).
FROM python:3.11-slim

# System deps: ffmpeg (audio/video decode for faster-whisper), tesseract (OCR).
RUN apt-get update && apt-get install -y --no-install-recommends \
    ffmpeg tesseract-ocr libtesseract-dev \
    && rm -rf /var/lib/apt/lists/*

WORKDIR /app
COPY requirements.txt .
RUN pip install --no-cache-dir -r requirements.txt

COPY app.py .

# Model caches persist on a mounted volume so repeated cold starts don't re-download.
ENV HF_HOME=/models/hf \
    MEDIA_WHISPER_SIZE=base \
    MEDIA_CAPTION_MODEL=microsoft/Florence-2-base \
    MEDIA_DEVICE=cpu

EXPOSE 8500
CMD ["uvicorn", "app:app", "--host", "0.0.0.0", "--port", "8500", "--timeout-keep-alive", "120"]
