FROM python:3.12-slim

WORKDIR /app

RUN apt-get update \
    && apt-get install -y --no-install-recommends libgomp1 \
    && rm -rf /var/lib/apt/lists/*

COPY requirements.txt .

RUN python -m pip install --no-cache-dir -r requirements.txt

COPY . .

COPY src/serving/model/7bdbb317f415435fb4891bd7feb65f54/artifacts/model /app/model
COPY src/serving/model/7bdbb317f415435fb4891bd7feb65f54/artifacts/feature_columns.txt /app/model/feature_columns.txt
COPY src/serving/model/7bdbb317f415435fb4891bd7feb65f54/artifacts/preprocessing.pkl /app/model/preprocessing.pkl


ENV PYTHONUNBUFFERED=1 \
    PYTHONPATH=/app/src

EXPOSE 8000

CMD ["python", "-m", "uvicorn", "src.app.main:app", "--host", "0.0.0.0", "--port", "8000"]