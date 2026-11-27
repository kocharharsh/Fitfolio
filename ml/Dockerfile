FROM python:3.12-slim

WORKDIR /app

# System deps for Pillow / onnxruntime / rembg
RUN apt-get update && apt-get install -y --no-install-recommends \
    libgl1 \
    libglib2.0-0 \
    && rm -rf /var/lib/apt/lists/*

COPY requirements.txt .
RUN pip install --no-cache-dir -r requirements.txt

COPY . .

ENV FITFOLIO_MOCK=false
ENV FITFOLIO_PRELOAD=true
ENV FITFOLIO_DEVICE=auto
ENV PORT=7860

EXPOSE 7860

CMD ["sh", "-c", "uvicorn service.main:app --host 0.0.0.0 --port ${PORT:-7860}"]
