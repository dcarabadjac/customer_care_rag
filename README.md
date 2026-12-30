# Customer Care RAG

Customer Care RAG — основной проект. Он подключает отдельные библиотеки для этапов RAG. Первый компонент — [parser_core](parser_core/), библиотека извлечения текста из PDF и нормализации тарифных таблиц.

Оба компонента — плоские Python-пакеты с общей конфигурацией проекта. `parser_core/` собирает результат парсинга, [`chunking/`](chunking/README.md) готовит поисковые чанки.

## Схема пайплайна

![Customer Care RAG Pipeline](pipeline-diagram.png)

## Запуск из исходников

Из корня проекта:

```bash
python -m pip install -r requirements.txt
```

Команда устанавливает только внешние зависимости. Из корня проекта Python загружает основной код и модуль парсера из исходников. Настройки сборки основного проекта находятся в корневом `pyproject.toml`. Вызов первого этапа пайплайна:

```python
from pipeline import parse_source

document = parse_source("data/my-document.pdf", source="moldindconbank/my-document")
print(len(document.pages), len(document.tariffs.records))
```

`parse_source()` применяет профиль Moldindconbank и возвращает страницы, логические таблицы, тарифные записи, предупреждения и ссылки на источники. API самого компонента описан в [README библиотеки](parser_core/README.md). Подготовка чанков выполняется модулем `chunking`. Индексация и генерация подключаются на следующих этапах.

## Интеграционный тест

Положите исходные PDF в `data/` и установите Jupyter в то же окружение:

```bash
python -m pip install jupyter
jupyter lab notebooks/01_test_parser.ipynb
```

[Первый ноутбук](notebooks/01_test_parser.ipynb) проверяет вызов парсера из основного проекта на условиях SMS-уведомлений и тарифах Premium.


## Парсинг и подготовка чанков

Запустите этапы отдельно из корня проекта:

```bash
python -m parser_core
python -m chunking --input parsed/documents.jsonl --output parsed/chunks.jsonl
```

Парсер читает PDF и сохраняет два файла. `parsed/pages.jsonl` содержит текст по страницам для ручной проверки. `parsed/documents.jsonl` содержит полный результат по одному документу на строку, включая таблицы, тарифы, примечания, ссылки и предупреждения нормализации. Чанкинг читает только этот полный экспорт. Можно проверить или перенести его перед запуском следующего этапа.

Из Python:

```python
from pipeline import read_parsed_documents
from chunking import prepare_chunks, write_chunks_jsonl

documents = read_parsed_documents("parsed/documents.jsonl")
chunks = (chunk for document in documents for chunk in prepare_chunks(document).chunks)
write_chunks_jsonl(chunks, "parsed/chunks.jsonl")
```

Экспорт содержит `id`, `embedding_text` и `metadata`. Обычный текст собирается по страницам с лимитом 1200 символов по умолчанию. Тарифная запись и её примечания сохраняются целиком. Таблицы сценариев разбиваются по сценариям, перечни услуг — по категориям. Таблица с неизвестной структурой сохраняется одним блоком и сопровождается предупреждением. Предупреждения о пропущенных тарифных строках выводятся при экспорте.

### Стратегии текстового чанкинга

| Стратегия | Правило |
| --- | --- |
| `paragraph` | Соседние абзацы одной страницы, до 1200 символов. Используется по умолчанию. |
| `sliding_window` | Окна до 1200 символов с перекрытием до 200 символов. Границы по возможности проходят между словами. |
| `section` | Новый чанк начинается с нумерованного заголовка или пункта. Длинный раздел разбивается с сохранением краткого заголовка. |

Выбор стратегии применяется к обычному тексту и общим текстовым правилам тарифов. Чанки тарифных записей и таблиц одинаковы во всех вариантах.

```bash
python -m chunking --strategy paragraph
python -m chunking --strategy sliding_window --max-chars 1200 --overlap-chars 200
python -m chunking --strategy section
```

По умолчанию варианты экспортируются в `parsed/chunks.jsonl`, `parsed/chunks-sliding_window.jsonl` и `parsed/chunks-section.jsonl`. В Python используйте `prepare_chunks(document, strategy="section")`.

[Ноутбук 02](notebooks/02_test_chunking.ipynb) создаёт выгрузки JSONL, сравнивает текстовые чанки на одной странице и проверяет совпадение тарифов и таблиц во всех выгрузках.

В разделе «Чанки с предупреждениями» ноутбук 02 показывает записи с `metadata.warnings`. Оранжевым отмечаются блок с неопределённой структурой или номер отсутствующего примечания. При пересборке отдельно видны предупреждения без соответствующего чанка.

## Разделы на нескольких страницах

Стратегия `section` обрабатывает текст всего PDF и сохраняет номера страниц
каждого фрагмента. Для проверки новой выгрузки в retriever используются
коллекции с префиксом `chunks_section_cross_page_`. Например, для OpenAI
`text-embedding-3-small` имя коллекции — `chunks_section_cross_page_openai_3_small`.

## Веб-чат

Из корня проекта запустите

```bash
python -m web_chat
```

Откройте [веб-чат](http://127.0.0.1:8080). По умолчанию используется
коллекция `chunks_semantic_080_bedrock_cohere_v4` в локальном Qdrant.
Для работы нужны готовая коллекция с индексом Stanza и `BEDROCK_KEY` в
окружении или `.env`. Облачные запросы могут тарифицироваться.

В разделе «Настройки RAG» доступны pipeline, reranker, режим реранжирования,
глубина кандидатов, Top-K, число чанков на подвопрос, модель и промпт.
По умолчанию используется R4 из сравнения результатов
(`semantic_080`, hybrid Stanza + LLM, декомпозиция и Cohere reranker).
Модель генерации берётся из `GENERATION_BEDROCK_MODEL` или
`GENERATION_OPENAI_MODEL`, по умолчанию GPT-6 Luna через Bedrock.
Кнопка восстановления возвращает настройки по умолчанию.

Адрес, коллекцию и модель эмбеддингов можно изменить при запуске

```bash
python -m web_chat --port 8081 --qdrant-url http://127.0.0.1:6333 \
  --collection chunks_semantic_080_bedrock_cohere_v4 \
  --embedding-model eu.cohere.embed-v4:0
```

Модель эмбеддингов должна совпадать с моделью индексации. Для локального BGE
нужны веса из `scripts/download_reranker.sh`. Для генерации через OpenAI API
нужен `OPENAI_API_KEY`. История хранится в текущей вкладке до обновления
страницы. Каждый вопрос обрабатывается отдельно. Под ответом показаны
процитированные документы и страницы.

## Эмбеддинги Amazon Bedrock

Для Amazon Titan Text Embeddings V2 задайте `BEDROCK_KEY` с разрешением
`bedrock:InvokeModel`. Для эмбеддингов по умолчанию используется регион Стокгольм
(`eu-north-1`); его можно изменить аргументом `--aws-region`. Экспериментальный
Cohere reranker использует Франкфурт (`eu-central-1`) по умолчанию. Локальному
BGE reranker регион AWS не нужен.

Вызовы InvokeModel отправляются через requests с ключом `BEDROCK_KEY`.

Для онлайн-сравнения Cohere reranker в `scripts/compare_bedrock_rerank.py`
укажите Bedrock API key в переменной `BEDROCK_KEY` файла `.env` или окружения.
В Retriever Eval реранкер BGE или Cohere можно выбрать в настройках поиска и
сравнения. В чате используйте `--reranker cohere`; по умолчанию
выбран BGE. Запросы Cohere платные и передают вопросы и тексты чанков в Bedrock.

Создайте коллекцию с векторами Titan для стратегии `paragraph`:

```bash
python -m indexing --input parsed/chunks.jsonl \
  --embedding-model amazon.titan-embed-text-v2:0 \
  --collection chunks_bedrock_titan_v2 \
  --qdrant-url http://127.0.0.1:6333
```

Для `section` и `sliding_window` используйте соответствующие выгрузки
`parsed/chunks-section.jsonl` и `parsed/chunks-sliding_window.jsonl`.
Имена коллекций по умолчанию: `chunks_section_cross_page_bedrock_titan_v2` и
`chunks_sliding_window_bedrock_titan_v2`.

Запустите `python -m retriever_eval` и выберите
`amazon.titan-embed-text-v2:0` в группе Amazon Bedrock. Для Titan используются
нормализованные векторы размерности 1024.

## Cohere Embed v4 через Amazon Bedrock

Для региона Stockholm используйте профиль Bedrock `eu.cohere.embed-v4:0`:

```bash
python -m indexing --input parsed/chunks.jsonl \
  --embedding-model eu.cohere.embed-v4:0 \
  --aws-region eu-north-1 \
  --collection chunks_bedrock_cohere_v4 \
  --qdrant-url http://127.0.0.1:6333
```

Для `section` и `sliding_window` укажите соответствующую выгрузку и коллекцию
`chunks_section_cross_page_bedrock_cohere_v4` или `chunks_sliding_window_bedrock_cohere_v4`.

Cohere через Bedrock поддерживает размерности 256, 512, 1024 и 1536.
Для размерности, отличной от 1536, укажите `--dimensions` и добавьте к
имени коллекции суффикс `_d<размерность>`. Например, для `paragraph` с
`--dimensions 512` используйте `chunks_bedrock_cohere_v4_d512`. Затем
выберите ту же размерность в интерфейсе.

## Вопросы и эталоны Retriever Eval

При первом запуске `python -m retriever_eval` импортирует
`eval/retriever_questions.jsonl` в `data/questions.sqlite3`. Последующие
запуски читают вопросы и эталонные чанки из SQLite. Для другого набора
укажите отдельный файл через `--database`.

Команда `python -m retriever_eval --cases eval/retriever_questions.jsonl`
заменяет набор вопросов и эталонов в выбранной базе. Кеш сохраняется для
неизменных ID и текстов вопросов. Удаление или изменение вопроса удаляет
его кеш. Перед заменой сохраните копию базы при остановленном сервере.

Поиск автоматически сохраняет ответы LLM, леммы Stanza и векторы float32.
Для предварительной обработки всего набора без Qdrant выполните

```bash
python -m retriever_eval --prepare hybrid_stanza_llm --embedding-model text-embedding-3-small
```

Выберите ту же модель и размерность (`--dimensions`), что и в интерфейсе.
Недостающие результаты требуют вызовов соответствующих моделей и могут
оплачиваться провайдером. Ключ LLM учитывает модель и хеш промпта.
После замены моделей Stanza измените `STANZA_CACHE_VERSION` (по умолчанию
`ro-v1`). Векторы привязаны к исходному тексту вопроса, модели и размерности.

Stanza сохраняет `Wi-Fi` как единый токен `wi-fi`, а валютные коды, такие как
`MDL`, `EUR` и `USD`, — без лемматизации в нижнем регистре. Для существующих коллекций
необходимо пересчитать леммы документов, чтобы они совпадали с новыми запросами:

```bash
python -m indexing.stanza_bm25 --collection chunks_bedrock_cohere_v4 --refresh
```

Подставьте нужное имя коллекции; для нескольких коллекций повторите
`--collection`. Обновление меняет лемматизированный текст в Qdrant и может занять
время. Векторные эмбеддинги не пересчитываются.

## Поиск Stanza + LLM

В режимах BM25 и гибридного поиска со Stanza + LLM модель OpenAI
обрабатывает вопрос. Для BM25 используются леммы Stanza, а для векторного
поиска — исходный вопрос без обработки LLM и Stanza. Требуются `OPENAI_API_KEY` и модель
`OPENAI_CHAT_MODEL` (по умолчанию `gpt-4.1-mini`).

При пакетной проверке вопросы подготавливаются группами до 20. В режимах
с LLM вопросы обогащаются отдельными параллельными запросами. Эмбеддинги
вопросов для Cohere через Bedrock и OpenAI запрашиваются пакетом, для Titan —
по одному. Результаты кэшируются и используются для всех выбранных стратегий.
Если подготовка пакета завершилась ошибкой, поиск повторяется по одному вопросу.

Для отдельного режима `BM25 · Stanza + LLM` установите Stanza из
`requirements.txt`, загрузите модели и подготовьте индекс коллекции:

```bash
python -c "import stanza; stanza.download('ro', model_dir='parsed/stanza_models', processors='tokenize,pos,lemma')"
python -m indexing.stanza_bm25 --collection chunks_section_with_parent_bedrock_cohere_v4
```

Stanza обрабатывает чанки и результат LLM локально, без стемминга. В OpenAI
отправляется только вопрос, LLM добавляет однокоренные слова в словарных формах.
Новые или обновлённые чанки в коллекции с индексом обрабатываются при upsert.
Для новой коллекции сначала выполните обычную индексацию, затем команду выше.

## Локальный BGE reranker в Retriever Eval

После установки зависимостей в .venv один раз скачайте модель
`BAAI/bge-reranker-v2-m3` (около 2,3 ГБ) в `parsed/bge-reranker-v2-m3`.

```bash
./scripts/download_reranker.sh
.venv/bin/python -m retriever_eval
```

В разделе «Вопросы» выберите «С BGE». В «Общей статистике» доступно
также «Сравнить без BGE и с BGE». По умолчанию ранжирование выключено.
RRF Inspection по-прежнему измеряет ранги непосредственно после RRF.

Для гибридного поиска BGE получает результат слияния RRF, для BM25 и
векторного поиска — выдачу соответствующего метода. Выберите 10, 20, 30
или 50 кандидатов. Модель оценивает пары из исходного вопроса и
`embedding_text` чанка, обрезая пару до 512 токенов. Большая оценка BGE
означает более высокую релевантность. Это логит, он может быть отрицательным.
В выдаче видны первые 10 результатов и их исходные позиции. Hit@5 и MRR@5
рассчитываются по первым пяти после сортировки.

Оценки сохраняются в таблице `reranker_scores` базы вопросов по версии модели
и хешам обоих текстов. Пересчёт статистики переиспользует оценки неизменных
пар. Модель загружается только при отсутствии нужных оценок. На Mac с MPS
используется FP16, на CPU — FP32. Одновременно обрабатывается один пакет
до четырёх пар. После прогона можно нажать «Выгрузить BGE из памяти».
Сам BGE работает локально. Выбранный поиск может обращаться к провайдерам
эмбеддингов или LLM, если для вопроса ещё нет готовых данных.

## LLM Router в Retriever Eval

В «Вопросах» и «Общей статистике» выберите LLM Router. Прямой запрос
тарифной позиции отключает BGE, остальные вопросы проходят через BGE.
Выбранный метод поиска при этом сохраняется. В «Общей статистике» можно
сравнить поиск без BGE, с BGE и с LLM Router. Oracle доступен отдельно и использует эталонный
тип, LLM Router получает только исходные тексты. Метрики классификации
считаются относительно категории tariff и учитывают фильтры интерфейса.

Классификация оплачивается отдельно от расширения запроса. Модель OpenAI
с поддержкой Structured Outputs задаётся через OPENAI_ROUTER_MODEL, затем
OPENAI_CHAT_MODEL, по умолчанию gpt-4.1-mini. В каждом запросе до 20 новых
вопросов. Решения записываются в question_processing со stage=router и ключом
из модели и хеша промпта. Пересчёт поисковых метрик сохраняет решения роутера.
