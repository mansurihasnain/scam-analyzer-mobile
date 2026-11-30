FROM python:3.11-slim

WORKDIR /app
ENV PYTHONDONTWRITEBYTECODE=1 \
    PYTHONUNBUFFERED=1 \
    DEBIAN_FRONTEND=noninteractive

RUN apt-get update && apt-get install -y --no-install-recommends \
        build-essential libsndfile1 ffmpeg curl ca-certificates && \
    rm -rf /var/lib/apt/lists/*

# Install CPU-only PyTorch wheels first to keep image size compact
RUN pip install --no-cache-dir --index-url https://download.pytorch.org/whl/cpu \
        torch torchaudio torchvision

COPY pyproject.toml README.md ./
COPY src ./src
COPY config.yaml ./

RUN pip install --no-cache-dir -e .

COPY ui ./ui
COPY tests ./tests
COPY models ./models

ENV SCAM_ANALYZER_HOME=/app
EXPOSE 8000 8501
CMD ["streamlit", "run", "ui/streamlit_app.py", "--server.headless", "true", "--server.port", "8501"]
