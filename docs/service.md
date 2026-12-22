# Сервис HDFS

FastAPI принимает полную историю блока и возвращает предсказание LightGBM + BM25 по Drain. Один объект — один `block_id`. Интерфейс для проверки: Swagger `/docs`.

## Запуск в Docker

Из корня репозитория:

```bash
cp .env.example .env
# Заменить POSTGRES_PASSWORD и соответствующий пароль в DATABASE_URL,
# JWT_SECRET и ADMIN_PASSWORD на свои значения.
docker compose up --build -d
```

В PowerShell вместо `cp` можно использовать `Copy-Item .env.example .env`. JWT_SECRET: случайная строка не короче 32 символов; ADMIN_PASSWORD: не короче 12. Рабочий `.env` исключён из Git.

Сервис: http://localhost:8000/docs. Готовность: http://localhost:8000/health. При запуске выполняются миграции Alembic, создаётся администратор и импортируются 34 сохранённых результата. Повторный запуск не дублирует данные. PostgreSQL хранит данные в именованном томе. Остановка: `docker compose down` (без `-v`, чтобы сохранить БД).

В контейнер входит только небольшой комплект обученной модели; скачивать датасет и обучать модель для запуска сервиса не требуется.

## Пример запроса

Получить токен (подставить пароль из `.env`):

```bash
curl -X POST http://localhost:8000/auth/token -H "Content-Type: application/json" -d '{"username":"admin","password":"YOUR_PASSWORD"}'
```

Скопировать `access_token`. В Swagger нажать **Authorize** и вставить токен. Для curl:

```bash
curl -X POST http://localhost:8000/forward -H "Content-Type: application/json" -H "Authorization: Bearer YOUR_TOKEN" --data-binary @examples/forward.json
curl http://localhost:8000/history?limit=10 -H "Authorization: Bearer YOUR_TOKEN"
```

На Windows использовать `curl.exe`; команды с JSON выше записаны для Bash. Тот же JSON можно вставить в `/docs`. Пример содержит две полные истории из публичного HDFS_v1: нормальную и аномальную. Ожидаемые оценки сохранены в `examples/expected.json`.

Вход: `blocks`, список от 1 до 32 объектов с `block_id` и `logs`. В каждом блоке от 1 до 1000 строк, длина строки до 8192 символов. Строки должны иметь исходный заголовок HDFS и содержать переданный block_id. Клиент передаёт полную историю в исходном порядке. Отсутствие части истории автоматически определить невозможно.

Ответ: ID записи истории, block_id, score, threshold, is_anomaly, unknown_templates, model_version, created_at. `score` — выход классификатора, а не гарантия сбоя. Неизвестные Drain-шаблоны превращаются в UNK и считаются в `unknown_templates`. При большом числе неизвестных шаблонов применимость модели следует проверять отдельно.

## Маршруты

| Маршрут | Назначение | Доступ |
|---|---|---|
| GET /info | Назначение и версия модели | Открытый |
| GET /health | БД, наличие схемы и загруженной модели | Открытый |
| POST /auth/token | Получить JWT | Логин и пароль |
| POST /forward | Предсказание и запись истории | JWT |
| GET /history | Своя история: limit, offset, anomaly, block_id | JWT |
| DELETE /history | Очистить собственную историю администратора и её статистику | JWT, admin |
| GET /stats | Число успешных запросов и блоков, аномалии, p50/p95/p99 | JWT |
| GET /models | Версия, порог и test F₂ модели | JWT |
| GET /experiments | Список: limit, offset, stage | JWT |
| GET /experiments/{id}/metrics | Результат выбранного исследования | JWT |
| GET /models/compare | Сравнение внутри заданных protocol_id, stage и evaluation_scope | JWT |

История и статистика привязаны к пользователю. Удаление чужих данных через API не предусмотрено. Статистика времени измеряется на стороне приложения от входа HTTP-запроса до подготовки записи статистики `/forward`, включая проверку JWT, инференс и отправку записей предсказаний в БД; финальный commit, формирование ответа и передача по сети не входят. Предсказания и статистика сохраняются одной транзакцией. Квантили считаются по сохранённым успешным вызовам, при отсутствии вызовов возвращается null. Удаление истории обнуляет эти счётчики.

Коды: 200 — чтение и вход, 201 — предсказания сохранены, 400 — некорректная история или повтор ID в батче, 401 — нет действующего токена, 403 — роль не разрешает удаление, 404 — эксперимент не найден, 422 — ошибка схемы, 503 — БД недоступна или миграции не применены. Ошибочный батч не сохраняется частично.

## Устройство

`service/routes.py` — маршруты; `schemas.py` — Pydantic v2; `inference.py` — замороженная модель; `db.py` — ORM, `repository.py` — операции БД; `security.py` — JWT и Depends; `config.py` — окружение; `bootstrap.py` — начальные данные. Миграции — `migrations/versions/`. Контейнер работает от USER app, база — PostgreSQL. Отдельный frontend и запуск обучения через API не требуются.

Пароли хранятся как Argon2-хэши. JWT имеет срок действия и проверяется готовой библиотекой PyJWT с фиксированным алгоритмом HS256. Публичной регистрации нет; начальный администратор создаётся из окружения. Обычный пользователь: `docker compose exec api python -m service.users reader`; пароль вводится в интерактивном запросе. Изменение ADMIN_PASSWORD при существующем пользователе не сбрасывает пароль автоматически. Сервис рассчитан на локальную демонстрацию; публикация вне localhost требует HTTPS и отдельной настройки доступа.

## Модель и исследования

Комплект `artifacts/hdfs1-v1/`: замороженный Drain, словарь, BM25, LightGBM, порог и manifest с SHA-256. Загрузка проверяет контрольную сумму. Сохраняется оригинальное предобучение на outer train: validation-подбор завершён до test. Сервис не меняет шаблоны и не дообучается на запросах. Для 199 полных test-блоков проверено совпадение оценок с прежними сохранёнными предсказаниями (ошибка не больше 1e-12); отчёт — `verification.json`.

Test F₂ = 0.998991. Test ранее использовался, оценка исследовательская. Текущие результаты коллег относятся к CV или validation; сравнение требует явного выбора протокола и стадии. Источник импорта: `reports/ml/metrics.jsonl`. При изменении журнала повторить `docker compose exec api python -m service.bootstrap`.

Скрипт `scripts/export_service_model.py` нужен только для повторного экспорта из локальных исследовательских артефактов и исходного HDFS_v1. При обычном запуске он не выполняется.

## Проверки

```bash
python -m pip install -r requirements-service-dev.txt
python -m ruff check service migrations tests/service
python -m mypy
python -m pytest tests/service -q
```

Тесты используют временную SQLite, реальные миграции, настоящую модель и TestClient. Проверяются совпадение оценок, атомарность батча, история, фильтры, JWT, срок токена, изоляция пользователей, admin-права, статистика, импорт и сравнение исследований. PostgreSQL проверяется отдельным контейнерным запуском: `python scripts/smoke_service.py` после `docker compose up --build -d`. Скрипт читает настройки из локального `.env`, не выводит пароль или JWT и сохраняет два демонстрационных предсказания.

Для запуска без Docker установить зависимости, задать DATABASE_URL на локальную БД (например `sqlite:///./service.db`), JWT_SECRET и ADMIN_PASSWORD, затем:

```bash
python -m alembic upgrade head
python -m service.bootstrap
python -m uvicorn service.main:create_app --factory
```

BASE: слои, Depends, миграции, Docker USER, тесты, фильтры/пагинация, защищённое удаление. PRO: дополнительно pyproject.toml, ruff, mypy и статистика времени.
