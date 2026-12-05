FROM python:3.12.9-slim

WORKDIR /app

ENV PYTHONPATH=/app/src \
    PYTHONHASHSEED=0 \
    PYTHONDONTWRITEBYTECODE=1

COPY requirements.txt .
RUN pip install --no-cache-dir -r requirements.txt

COPY . .

CMD ["sh", "-c", "python -m bondengine.cli --input data/sample_bonds.csv --output out/results.csv --errors out/errors.csv && echo '--- out/results.csv (first 5 lines) ---' && head -n 5 out/results.csv && echo '--- out/errors.csv ---' && cat out/errors.csv"]
