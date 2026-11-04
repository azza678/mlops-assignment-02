FROM python:3.11.18-slim AS trainer

WORKDIR /build

COPY requirements-train.txt .

RUN pip install --no-cache-dir -r requirements-train.txt

COPY training/ ./training/

COPY data/raw/breast_cancer.csv ./data/raw/breast_cancer.csv

COPY params.yaml ./params.yaml

RUN python training/train.py \
    --data-path data/raw/breast_cancer.csv \
    --output-dir artifacts \
    --model-version 1.0.0