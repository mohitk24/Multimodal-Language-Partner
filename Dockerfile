FROM python:3.13-slim

RUN apt-get update && apt-get install -y --no-install-recommends \
        tesseract-ocr tesseract-ocr-eng tesseract-ocr-spa tesseract-ocr-deu tesseract-ocr-rus \
        tesseract-ocr-jpn tesseract-ocr-chi-sim tesseract-ocr-kor \
        ffmpeg libgomp1 \
    && rm -rf /var/lib/apt/lists/*

RUN useradd -m -u 1000 app
WORKDIR /app

COPY requirements.txt .
RUN pip install --no-cache-dir torch --index-url https://download.pytorch.org/whl/cpu \
    && pip install --no-cache-dir -r requirements.txt

COPY --chown=app:app . .

RUN mkdir -p /app/data && chown -R app:app /app/data
ENV DATA_DIR=/app/data \
    HF_HOME=/app/data/hf \
    HOST=0.0.0.0 \
    PORT=7860 \
    PYTHONUNBUFFERED=1
USER app

EXPOSE 7860

HEALTHCHECK --interval=30s --timeout=5s --start-period=120s --retries=5 \
    CMD python -c "import urllib.request as u; u.urlopen('http://127.0.0.1:7860/api/health', timeout=4)"

CMD ["python", "frontend.py"]