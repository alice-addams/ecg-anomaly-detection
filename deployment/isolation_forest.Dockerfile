FROM python:3.11-slim
WORKDIR /app
ENV PYTHONUNBUFFERED=1 PYTHONPATH=/app
COPY requirements-model.txt .
RUN pip install --no-cache-dir -r requirements-model.txt
COPY src ./src
EXPOSE 8001
CMD ["uvicorn", "src.models.isolation_forest.app:app", "--host", "0.0.0.0", "--port", "8001"]
