# ECG Anomaly Detection (исследовательское ПО, не диагностика)

## Запуск сервисов
    cp .env.example .env          # задайте POSTGRES_PASSWORD
    docker compose up -d --build
    docker compose ps             # 5 сервисов должны стать healthy
    curl http://localhost:8000/api/v1/health      # Swagger: http://localhost:8000/docs

## GUI (на хосте)
    pip install -r requirements.txt
    python -m src.gui.main        # адрес backend: BACKEND_URL (по умолчанию http://localhost:8000)

## Тесты
    pytest tests/ -v              # тесты, которым нужны БД, FastAPI или docker, пропускаются автоматически

Порядок работы: Данные (загрузить CTRL/ARRH CSV) -> Обучение -> Расчёт.
