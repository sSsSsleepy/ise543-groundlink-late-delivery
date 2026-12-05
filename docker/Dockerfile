# One image for every pipeline component and for the online endpoint, so training,
# batch inference and serving run the same preprocessing and model code.
FROM python:3.12-slim

ENV PYTHONUNBUFFERED=1 PIP_NO_CACHE_DIR=1 PYTHONPATH=/app
RUN apt-get update && apt-get install -y --no-install-recommends libgomp1 && rm -rf /var/lib/apt/lists/*
COPY requirements.txt /tmp/requirements.txt
RUN pip install -r /tmp/requirements.txt
COPY groundlink /app/groundlink
WORKDIR /app
EXPOSE 8080
CMD ["uvicorn", "groundlink.serve:app", "--host", "0.0.0.0", "--port", "8080"]
