FROM python:3.12-slim
# XGBoost needs the OpenMP runtime
RUN apt-get update && apt-get install -y --no-install-recommends libgomp1 && rm -rf /var/lib/apt/lists/*
WORKDIR /app
COPY requirements.lock pyproject.toml README.md ./
RUN pip install --no-cache-dir -r requirements.lock
COPY src ./src
COPY data/synthetic_ledger.csv ./data/
COPY results/results.json ./results/
# The model is trained during the build, on synthetic data only
RUN pip install --no-cache-dir --no-deps . && python -m cokeeper.train
RUN useradd --create-home appuser
USER appuser
EXPOSE 8000
CMD ["uvicorn", "cokeeper.api:app", "--host", "0.0.0.0", "--port", "8000"]
