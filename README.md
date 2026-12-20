# Прогноз следующего этапа работы учащегося в Python IDE (TutorTrace)

[![tests](https://github.com/elina-nevrova/mlops/actions/workflows/tests.yml/badge.svg)](https://github.com/elina-nevrova/mlops/actions/workflows/tests.yml)

По действиям учащегося за последние 30 секунд и накопленной телеметрии модель предсказывает первый размеченный этап, начинающийся в момент закрытия окна или позже. Окна строятся с шагом 5 секунд. Классы описывают редактирование кода (`implementing`), отладку (`debugging`), тестирование (`testing`), обращение за помощью (`seekingHelp`) и сегменты обдумывания по автоматической разметке (`thinking`).

## Данные и оценка

Используются оконные CSV групп D1 и D2, решавших задачу **GradeBook** на Python. В D1 проводится групповая валидация по учащимся и обучение на всей пригодной части группы. D2 отведена для теста. Два ID, встречающиеся в обеих группах, исключаются из D1. После отбора окон с целевой меткой `label_next_state` остаются 12 132 окна от 173 учащихся для обучения и 8 148 окон от 106 учащихся для тестирования. Источник данных — [TutorTrace / IDETrace](https://github.com/divadbaroon/TutorTrace_dataset_and_benchmark).

Модель получает 16 числовых признаков из белого списка [schema.py](tutortrace/schema.py). В него входят счётчики правок, запусков, ошибок, тестов и обращений к помощнику, характеристики пауз и накопленные показатели. `error_self_fix` считает ошибки, после которых в том же окне была правка. `student_id` используется для разбиения. Признаки, рассчитанные ретроспективно по полной последовательности состояний, и колонки с будущими метками исключены. `prior_no_effort_rate` исключён, поскольку генератор может использовать более поздний ответ помощника.

| Модель | Macro-F1, валидация D1 | Macro-F1, тест D2 | Accuracy, тест D2 |
| --- | ---: | ---: | ---: |
| Самый частый класс | 0,102 | 0,096 | 31,4% |
| Логистическая регрессия | 0,332 | 0,322 | 34,7% |
| Случайный лес | 0,430 | 0,367 | 49,3% |
| Градиентный бустинг с историей окон | 0,483 | 0,413 | 57,6% |
| Градиентный бустинг с историей и балансировкой классов | **0,507** | **0,4165** | 51,0% |

Для бустинга к текущему окну добавляются признаки шести последних доступных окон того же учащегося, интервалы между ними и оценка числа новых правок. История строится по времени до исключения строк без целевой метки. При отсутствии истории Pipeline использует прежний случайный лес. На D2 полнота класса `testing` выросла с 3,0% до 17,2%, а `seekingHelp` — с 11,4% до 20,0%. Точность положительных прогнозов для `testing` составила 6,7%.

Дополнительная проверка переноса на задачу Playlist в D3 дала macro-F1 0,466 против 0,392 у прежней модели. Для проверки использованы 4 479 размеченных окон от 66 учащихся после исключения ID обучающей выборки. Модели обучены на D1.

Контейнер выбирает модель по macro-F1 на валидации D1. В тестовом отчёте есть матрица ошибок и метрики каждого класса. У случайного леса полнота `seekingHelp` составляет 11,4%, а `testing` — 3,0%. В D2 у 53,5% исходных окон отсутствует следующая метка. Метрики характеризуют размеченные окна этой группы. Генератор исходных CSV также пропускает окна, в которых учащийся набирает текст в чате.

## Запуск с локальным S3

Docker и Python 3.12, команды выполняются из корня репозитория

1. Создайте виртуальное окружение, установите зависимости и скопируйте шаблон энвов

   ```bash
   python -m venv .venv
   source .venv/bin/activate
   python -m pip install -r requirements-notebooks.txt
   cp .env.example .env
   ```


2. В `.env` задайте собственные значения `AWS_ACCESS_KEY_ID` и `AWS_SECRET_ACCESS_KEY` для MinIO, укажите `S3_ENDPOINT_URL=http://127.0.0.1:19000`, оставьте `AWS_DEFAULT_REGION=us-east-1` и URI из шаблона.

3. Запустите S3 и загрузите в него CSV. Параметр `--from-upstream` получает два файла из исходного репозитория и проверяет SHA-256. Этот режим подходит для запуска из скопированного текущего репозитория

   ```bash
   docker compose -f compose.yaml -f compose.local.yaml up -d s3
   python -m tutortrace.upload --create-bucket --from-upstream
   ```

   Если каталог `TutorTrace_dataset_and_benchmark` уже находится в корне проекта, можно убрать `--from-upstream` и использовать локальные файлы. Другой каталог с двумя CSV передаётся через `--source-dir`.

4. Запустите обучение и API.

   ```bash
   docker compose -f compose.yaml -f compose.local.yaml up --build -d
   docker compose -f compose.yaml -f compose.local.yaml ps -a
   ```

   Сервис `train` должен завершиться со статусом `Exited (0)`. Сервис `api` стартует следом и получает статус `healthy`. MinIO и API слушают на локальных портах 19000 и 18080. Порты задаются в `.env`.

## Запуск с существующим S3

Переместите `deployment_1_windows.csv` и `deployment_2_windows.csv` в S3 и укажите их адреса в `S3_TRAIN_URI` и `S3_TEST_URI` в формате `s3://bucket/key`. Для AWS S3 оставьте `S3_ENDPOINT_URL` пустым. Для совместимого хранилища задайте адрес, доступный из контейнера. Передайте `AWS_ACCESS_KEY_ID`, `AWS_SECRET_ACCESS_KEY`, `AWS_DEFAULT_REGION` и, при необходимости, `AWS_SESSION_TOKEN` через окружение или локальный `.env`. Для обучения достаточно доступа на чтение двух объектов. Ключи из `.env` исключены из Git и контекста сборки Docker.

```shell
docker compose up --build -d
docker compose ps -a
docker compose logs train
```

`train` читает CSV напрямую через `boto3`, обучает `sklearn.pipeline.Pipeline` и сохраняет `model.pkl` и `metrics.json` в volume `model`. `api` монтирует этот volume только для чтения, загружает Pipeline при старте и использует ту же схему признаков. Файл модели создаётся при запуске.

Если вы заменили объекты в S3 по тем же URI, выполните `docker compose up --build --force-recreate -d train api` с той же конфигурацией Compose. Новый API загрузит новый артефакт после завершения обучения.

## Запрос прогноза

Чтобы использовать историю, передайте в поле `history` до шести последних окон этой сессии в порядке возрастания `time_since_session_start_s`. Каждое содержит те же 16 полей, что и текущее окно. Время каждого предыдущего окна должно быть меньше времени текущего. Готовый запрос приведён в [window_with_history.json](examples/window_with_history.json). Для запроса с одним окном используйте пример ниже.

```bash
curl -f http://127.0.0.1:18080/health
curl -f -X POST http://127.0.0.1:18080/predict -H "Content-Type: application/json" --data-binary "@examples/window.json"
```

Интерактивная документация доступна по адресу `http://127.0.0.1:18080/docs`.

## Ноутбуки и структура проекта

При настроенном доступе к S3 запустите `python -m jupyterlab` и выполните ячейки сверху вниз. Каждый ноутбук читает данные из S3 самостоятельно.

| Файл | Назначение |
| --- | --- |
| [notebooks/01_training.ipynb](notebooks/01_training.ipynb) | Чтение S3, разбиение по учащимся, обучение и сравнение моделей |
| [notebooks/02_pipeline.ipynb](notebooks/02_pipeline.ipynb) | Отбор числовых колонок через ColumnTransformer, обучение Pipeline, сохранение и проверка после повторной загрузки |
| [tutortrace/train.py](tutortrace/train.py) | Полный запуск обучения без Jupyter |
| [app.py](app.py) | Streamlit-отчёт по результатам инференса и сравнение двух выборок |
| [tutortrace/batch.py](tutortrace/batch.py), [tutortrace/monitoring.py](tutortrace/monitoring.py) | Пакетные предсказания в CSV и статистики для отчёта |
| [tutortrace/api.py](tutortrace/api.py) | Загрузка артефакта и контракт JSON |
| [Dockerfile.train](Dockerfile.train), [Dockerfile.api](Dockerfile.api) | Отдельные образы обучения и API |
| [compose.yaml](compose.yaml), [compose.local.yaml](compose.local.yaml) | Порядок запуска и общий volume, дополнительный сервис MinIO для локальной проверки |

Обучение без Docker запускается командой `python -m tutortrace.train`. Она пишет `artifacts/model.pkl` и `artifacts/metrics.json`.

## Тесты

Тесты не требуют S3, Docker и полного обучения. Данные генерируются на лету (6–8 учащихся по 10–12 окон), S3-клиент подменяется объектом с методом `get_object`, Pipeline обучается с уменьшенным числом деревьев и итераций.

```shell
python -m pip install -r requirements-dev.txt
pytest
```

| Файл | Что проверяется |
| --- | --- |
| [tests/test_data.py](tests/test_data.py) | Разбор S3 URI, чтение CSV через мок S3, признаки истории, отказ на неверных данных, исключение общих ID и строк без метки, чтение локальных CSV |
| [tests/test_pipeline.py](tests/test_pipeline.py) | Отбор и порядок колонок в ColumnTransformer, число прогнозов и вероятности, выбор модели при отсутствии истории, сохранение и загрузка с совпадением прогнозов |
| [tests/test_api.py](tests/test_api.py) | `GET /health` и `POST /predict` через FastAPI `TestClient` на примерах из `examples/`, совпадение ответа с Pipeline, HTTP 422 на неверный запрос |
| [tests/test_monitoring.py](tests/test_monitoring.py), [tests/test_app.py](tests/test_app.py) | Пакетные предсказания, статистики сдвига на заданных распределениях, отрисовка Streamlit-приложения через `AppTest` |

## CI

Workflow [tests.yml](.github/workflows/tests.yml) запускается на каждый `push` и `pull_request`: устанавливает Python 3.12, зависимости из `requirements-dev.txt` и выполняет `pytest`. Секреты S3, Docker, MLflow-сервер и обучение на полных данных не нужны. История запусков доступна на вкладке [Actions](https://github.com/elina-nevrova/mlops/actions/workflows/tests.yml).


## Эксперименты в MLflow

[03_mlflow.ipynb](notebooks/03_mlflow.ipynb) использует MLflow как библиотеку без UI, запуски хранятся локально в SQLite `mlflow.db` и `mlruns/` в корне проекта. Если каталог `TutorTrace_dataset_and_benchmark` лежит в корне проекта, ноутбук читает CSV оттуда (`load_splits(data_dir)`), иначе из S3.

В каждом запуске обучается Pipeline из `tutortrace.pipeline`. Логируются гиперпараметры, macro-F1, accuracy, F1 и полнота каждого класса на D2, матрица ошибок и сам Pipeline (`mlflow.sklearn`, формат cloudpickle). Сравнение строится через `mlflow.search_runs()`.

| Запуск | Модель | Macro-F1, D2 | Accuracy, D2 |
| --- | --- | ---: | ---: |
| `hgb_history_lr015_leaves31` | бустинг с историей, `learning_rate=0.15`, 80 итераций, 31 лист | **0,418** | **53,7%** |
| `hgb_history_lr007` | бустинг с историей, `learning_rate=0.07`, 120 итераций | 0,417 | 51,0% |
| `rf_250_leaf5` | случайный лес, 250 деревьев, `min_samples_leaf=5` | 0,367 | 49,3% |
| `rf_100_leaf20_depth10` | случайный лес, 100 деревьев, `min_samples_leaf=20`, `max_depth=10` | 0,358 | 43,6% |

Более быстрый бустинг немного выигрывает по macro-F1, но полнота `testing` у него падает с 17,2% до 7,6%. Модель для API по-прежнему выбирается по валидации D1.


## Анализ предсказаний в Streamlit

```shell
python -m pip install -r requirements-app.txt
streamlit run app.py
```

Приложение откроется на `http://localhost:8501`. В боковой панели загружаются два CSV: базовая и новая выборки. Обязательна колонка `next_state`. Вероятности `prob_<класс>`, `student_id`, `window_end_s` и истинная метка `label_next_state` необязательны. Без загрузки используются готовые примеры из [examples/predictions](examples/predictions). Это предсказания текущей модели для всех окон D2 (задача GradeBook, базовая выборка) и D3 (задача Playlist, новая выборка). Обращение к API не требуется. Свой CSV можно получить из оконного CSV TutorTrace командой `python -m tutortrace.batch <windows.csv> <predictions.csv>`.

Для каждой выборки показываются число объектов и учащихся, самый частый класс, средняя уверенность, доля прогнозов с уверенностью ниже 0,5 и средняя энтропия. При наличии меток выводятся также accuracy и macro-F1. Графики показывают доли классов в двух выборках, распределение уверенности, среднюю вероятность каждого класса и состав прогнозов по ходу сессии. Распределения предсказаний сравниваются по PSI, расстоянию Йенсена — Шеннона и χ²-тесту, уверенность — по KS-тесту.

На примерах PSI равен 0,256, то есть сдвиг сильный. Доля прогнозов `seekingHelp` снижается с 42,1% до 19,4%, `debugging` растёт с 27,2% до 38,7%, средняя уверенность падает с 0,695 до 0,641. При этом на размеченных окнах D3 macro-F1 выше (0,466 против 0,416), поэтому сдвиг прогнозов сам по себе не означает падения качества.

Примеры получены из данных TutorTrace=
