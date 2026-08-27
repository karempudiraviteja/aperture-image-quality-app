FROM python:3.11-slim

# OpenCV needs a couple of shared libs not present in the slim base image
RUN apt-get update && apt-get install -y --no-install-recommends \
    libgl1 libglib2.0-0 \
    && rm -rf /var/lib/apt/lists/*

WORKDIR /app

COPY backend/requirements.txt ./backend/requirements.txt
RUN pip install --no-cache-dir -r backend/requirements.txt

COPY ml ./ml
COPY backend ./backend

# Train the model at build time so the image is self-contained and
# reproducible from source with no external downloads. Training is fast
# (~10s) since it runs on synthetically generated data with classical
# feature extraction, not deep-network training.
RUN cd ml && python train.py

RUN mkdir -p /app/data

ENV DATABASE_URL=sqlite:////app/data/analysis.db
ENV PYTHONUNBUFFERED=1

EXPOSE 8000

CMD ["uvicorn", "backend.main:app", "--app-dir", "/app", "--host", "0.0.0.0", "--port", "8000"]
