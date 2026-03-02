FROM python:3.11-slim

ENV PYTHONDONTWRITEBYTECODE=1 \
    PYTHONUNBUFFERED=1

RUN apt-get update && apt-get install -y --no-install-recommends \
    git \
    ffmpeg \
    && rm -rf /var/lib/apt/lists/*

WORKDIR /app

COPY requirements.txt .
# Вариант CUDA: cu118 (старые GPU), cu121, cu124 (RTX 40xx), cu128 (RTX 50xx Blackwell).
# Сборка для RTX 5060 Ti: docker compose build --build-arg TORCH_CUDA=cu128 tts
ARG TORCH_CUDA=cu121
ENV TORCH_CUDA=${TORCH_CUDA}

RUN pip install --no-cache-dir fastapi "uvicorn[standard]" python-multipart "huggingface_hub>=0.20.0" "TTS==0.22.0" "transformers==4.40.2"
# PyTorch с CUDA: для cu128 (RTX 50xx) нужен PyTorch 2.7, для остальных — 2.4
RUN if [ "$TORCH_CUDA" = "cu128" ]; then \
      pip install --no-cache-dir torch==2.7.0 torchaudio==2.7.0 --index-url https://download.pytorch.org/whl/cu128; \
    else \
      pip install --no-cache-dir torch==2.4.0 torchaudio==2.4.0 --index-url https://download.pytorch.org/whl/${TORCH_CUDA}; \
    fi

COPY server.py entrypoint.py .

EXPOSE 9000

CMD ["python", "entrypoint.py"]

