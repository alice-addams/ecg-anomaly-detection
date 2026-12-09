FROM python:3.11-slim
WORKDIR /app
ENV PYTHONUNBUFFERED=1 PYTHONPATH=/app
COPY requirements-model.txt .
RUN pip install --no-cache-dir -r requirements-model.txt
COPY src ./src
EXPOSE 8003
CMD ["uvicorn", "src.models.mahalanobis.app:app", "--host", "0.0.0.0", "--port", "8003"]
