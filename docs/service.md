# Сервис HDFS

FastAPI определяет аномалии по полной истории блока. Модель: LightGBM + BM25 по Drain. Интерфейс проверки: `/docs`.

## Запуск

Из корня проекта:

```bash
cp .env.example .env
# Задать пароли БД и администратора, JWT_SECRET.
docker compose up --build -d
```

В PowerShell: `Copy-Item .env.example .env`. Пароль в DATABASE_URL должен совпадать с POSTGRES_PASSWORD. JWT_SECRET: случайная строка от 32 символов. ADMIN_PASSWORD: от 12 до 256 символов. Файл `.env` не входит в Git.

Swagger: http://localhost:8000/docs. Готовность: http://localhost:8000/health.

При запуске применяются миграции, создаётся администратор и загружаются 34 результата исследований. Модель входит в комплект, датасет скачивать не нужно. Данные PostgreSQL сохраняются в томе. Остановка: `docker compose down`; ключ `-v` удалит том с БД.

## Пример

Команды ниже для Bash. В Windows использовать `curl.exe` или форму `/docs`.

```bash
curl -X POST http://localhost:8000/auth/token -H "Content-Type: application/json" -d '{"username":"admin","password":"YOUR_PASSWORD"}'
curl -X POST http://localhost:8000/forward -H "Content-Type: application/json" -H "Authorization: Bearer YOUR_TOKEN" --data-binary @examples/forward.json
curl 'http://localhost:8000/history?limit=10' -H "Authorization: Bearer YOUR_TOKEN"
```

YOUR_PASSWORD взять из `.env`, YOUR_TOKEN из поля `access_token` ответа. В Swagger токен вводится через **Authorize**. Пример содержит нормальный и аномальный блок; ожидаемые оценки лежат в `examples/expected.json`.

## Данные

Вход: `blocks`, до 32 объектов с `block_id` и `logs`. ID блока ограничен 100 символами. На блок допускается до 1000 строк, до 8192 символов в каждой. Строки должны иметь заголовок HDFS и содержать указанный ID. Передаётся полная история в исходном порядке; полноту проверяет клиент.

Ответ: ID записи, block_id, score, threshold, is_anomaly, unknown_templates, model_version, created_at. Неизвестные шаблоны считаются в `unknown_templates`. При большом их числе модель может быть неприменима к этим логам.

## Маршруты

| Маршрут | Назначение | Доступ |
|---|---|---|
| GET /info | Назначение и версия модели | Открытый |
| GET /health | Готовность БД и модели | Открытый |
| POST /auth/token | Получить JWT | Логин и пароль |
| POST /forward | Предсказание и запись истории | JWT |
| GET /history | Своя история: limit, offset, anomaly, block_id | JWT |
| DELETE /history | Очистить свою историю и статистику | JWT, admin |
| GET /stats | Вызовы, блоки, аномалии, p50/p95/p99 | JWT |
| GET /models | Версия, порог и test F₂ | JWT |
| GET /experiments | Результаты: limit, offset, stage | JWT |
| GET /experiments/{id}/metrics | Метрики эксперимента | JWT |
| GET /models/compare | Сравнение по protocol_id, stage, evaluation_scope | JWT |

Предсказания и статистика записываются одной транзакцией. Ошибочный батч не сохраняется частично. История доступна только её владельцу. Квантили измеряют обработку успешных `/forward` до записи статистики; финальный commit, формирование ответа и сеть не входят. При отсутствии вызовов квантили равны null. Удаление истории обнуляет статистику.

Коды: 200 (чтение и вход), 201 (предсказания сохранены), 400 (неверная история), 401 (нет действующего токена), 403 (нет прав), 404 (эксперимент не найден), 422 (неверный формат), 503 (ошибка БД).

## Устройство

`service/`: routes (API), schemas (Pydantic), inference (модель), db и repository (БД), security (JWT), config (настройки). Сессия БД и пользователь передаются через Depends. Миграции находятся в `migrations/`. Контейнер работает от обычного пользователя app.

Пароли хранятся как Argon2-хэши, JWT проверяет PyJWT. Администратор создаётся из окружения. Новый пользователь: `docker compose exec api python -m service.users reader`; пароль вводится отдельно. Изменение ADMIN_PASSWORD не сбрасывает пароль существующего пользователя. Запуск привязан к localhost; для публикации нужен HTTPS.

## Модель

`artifacts/hdfs1-v1/` содержит замороженный Drain, словарь, BM25, LightGBM и порог. При загрузке проверяется SHA-256. Сервис не дообучается на запросах. На 199 test-блоках получены те же оценки, что в исследовании; отчёт находится в `verification.json`.

Test F₂ = 0.998991. Test использовался ранее, оценка исследовательская. CV, validation и test сравниваются отдельно. Импорт результатов: `reports/ml/metrics.jsonl`. После его изменения выполнить `docker compose exec api python -m service.bootstrap`.

Повторный экспорт модели: `python scripts/export_service_model.py`. Для него нужны локальные исследовательские артефакты и исходный HDFS_v1. Обычный запуск их не требует.

## Проверки

```bash
python -m pip install -r requirements-service-dev.txt
python -m ruff check service migrations tests/service
python -m mypy
python -m pytest -q
python scripts/smoke_service.py
```

Последняя команда проверяет запущенный Docker-сервис и сохраняет два примера в историю. Тесты API используют временную SQLite, миграции, настоящую модель и TestClient. Проверены JWT, права, валидация, история, статистика, откат транзакции и сравнение результатов. PostgreSQL проверен в Docker.

Без Docker: задать DATABASE_URL, JWT_SECRET и ADMIN_PASSWORD, затем выполнить `python -m alembic upgrade head`, `python -m service.bootstrap`, `python -m uvicorn service.main:create_app --factory`.

BASE: слои, Depends, миграции, Docker USER, тесты, фильтры, пагинация и удаление. PRO: дополнительно pyproject.toml, ruff, mypy и статистика времени.

## Команда и распределение ответственности

| Участник | Ответственность |
|---|---|
| Владислав Самсонов | Комплект модели и Drain, `/forward`, интеграция с историей, проверка предсказаний и общего сценария |
| Данил Егоров | Архитектура, конфигурация, Alembic, ruff, mypy и требования PRO |
| Дмитрий Герасимов | JWT, роли, SQLAlchemy, история, фильтры, пагинация и защищённое удаление |
| RoMaIlIka | Docker Compose, тесты API, CI, примеры запросов и инструкция запуска |
