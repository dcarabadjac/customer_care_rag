# Парсер документов для RAG

## Установка и зависимости

Требуется Python 3.10 или новее. Из папки `parser-core` выполните:

```bash
python -m pip install -r requirements.txt
```

`requirements.txt` устанавливает локальный пакет `rag-document-parser`. Его единственная прямая зависимость для работы — `pdfplumber==0.11.9`. `pip` автоматически устанавливает зависимости самого `pdfplumber`. `setuptools>=61` используется при сборке пакета. Остальной код использует стандартную библиотеку Python.


## Вызов из пайплайна

```python
from document_parser import DocumentParser, PdfParser, parse_document
from document_parser.moldindconbank import MoldindconbankProfile

parser = DocumentParser([PdfParser(MoldindconbankProfile())])
document = parse_document(
    "/path/to/tariff.pdf",
    parser=parser,
    source="tariffs/premium.pdf",
)

for record in document.pages:
    print(record.source, record.page.number, record.page.text)

for tariff in document.tariffs.records:
    print(tariff.code, tariff.package, tariff.value)

for warning in document.tariffs.warnings:
    print(warning)
```

`parse_document()` открывает каждый PDF один раз и возвращает постраничные данные вместе с тарифными записями. `source` задаёт идентификатор, который пайплайн может сопоставить с адресом оригинала. Если пропустить `parser`, используется универсальный PDF-адаптер. Если пропустить `source`, используется имя файла. Для других форматов можно зарегистрировать адаптер в `DocumentParser`.

`document.pages` содержит исходные данные парсинга, включая полный текст страниц, таблицы и примечания. `document.tariffs.records` содержит нормализованные операции, пакеты, значения и ссылки на страницы. Эти поля служат входными данными для подготовки чанков. Вычисление эмбеддингов, поиск и вызов LLM выполняются в RAG-пайплайне.

Парсер использует текстовый слой PDF.
