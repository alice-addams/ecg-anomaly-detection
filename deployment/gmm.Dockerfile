FROM python:3.11-slim
WORKDIR /app
ENV PYTHONUNBUFFERED=1 PYTHONPATH=/app
COPY requirements-model.txt .
RUN pip install --no-cache-dir -r requirements-model.txt
COPY src ./src
EXPOSE 8002
CMD ["uvicorn", "src.models.gmm.app:app", "--host", "0.0.0.0", "--port", "8002"]
