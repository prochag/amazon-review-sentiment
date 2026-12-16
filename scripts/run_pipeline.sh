#!/usr/bin/env bash
# Run the modeling pipeline end to end (from the project root).
# Data steps (S3 + Athena) are in sql/01_create_tables.sql and sql/02_create_sample.sql.
set -euo pipefail

echo "Step 1: Sync the modeling sample from S3"
aws s3 sync s3://sagemaker-us-east-1-139474588633/final/sample/ data/samples/reviews/ --quiet

echo "Step 2: Train models (validation scores, MLflow)"
uv run python -m amazon_review_sentiment.train

echo "Step 3: Evaluate all models on the test split"
uv run python -m amazon_review_sentiment.evaluate --model all

echo "Step 4: Code quality and tests"
uv run ruff check .
uv run pytest -v

echo "***** Pipeline completed *****"
