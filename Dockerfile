FROM python:3.12-slim-bookworm
WORKDIR /app
ENV PYTHONDONTWRITEBYTECODE=1 PYTHONUNBUFFERED=1 OMP_NUM_THREADS=2 OPENBLAS_NUM_THREADS=1     MOBILITY_DB=/app/runtime/monitor.db
COPY requirements.txt .
RUN pip install --no-cache-dir -r requirements.txt
COPY mobility ./mobility
COPY artifacts ./artifacts
COPY data/processed ./data/processed
COPY web ./web
RUN useradd --uid 10001 --no-create-home mobility && mkdir /app/runtime && chown mobility:mobility /app/runtime
USER mobility
EXPOSE 8000
CMD ["python", "-m", "uvicorn", "mobility.api:app", "--host", "0.0.0.0", "--port", "8000"]
