# Сравнение RAG

Средние по сохранённым оценкам. n показывает число вопросов с оценкой. Для совместного прогона метрики Retriever берутся по вопросам этого прогона. Прочерк означает отсутствие сопоставимой оценки.

| Набор | Этап | Top-K | Настройки | Модель | n | C.Prec | C.Rec | Faith | Rel | F.Prec | F.Rec | F1 |
|---|---|---:|---|---|---:|---:|---:|---:|---:|---:|---:|---:|
| base | Generation · gold | — | R1 | global.openai.gpt-6-luna | 20 | — | — | 0.950 (20) | 0.960 (20) | 0.950 (20) | 1.000 (20) | 0.950 (20) |
| base | Retrieval + Generation | 10 | R2 | global.openai.gpt-6-luna | 20 | 0.883 (20) | 0.975 (20) | 0.992 (20) | 0.970 (20) | 0.938 (20) | 0.950 (20) | 0.912 (20) |
| base | Retrieval + Generation | 5 | R2 | global.openai.gpt-6-luna | 20 | 0.939 (20) | 0.975 (20) | 1.000 (20) | 0.990 (20) | 0.958 (20) | 1.000 (20) | 0.973 (20) |
| base | Retriever | 10 | R2 | — | 20 | 0.883 (20) | 0.975 (20) | — | — | — | — | — |
| base | Retriever | 5 | R2 | — | 20 | 0.939 (20) | 0.975 (20) | — | — | — | — | — |
| multi_ro | Generation · gold | — | R1 | global.openai.gpt-6-luna | 50 | — | — | 0.963 (50) | 0.965 (50) | 0.987 (50) | 0.953 (50) | 0.963 (50) |
| multi_ro | Retrieval + Generation | 10 | R3 | global.openai.gpt-6-luna | 1 | 0.745 (1) | 0.500 (1) | 0.800 (1) | 1.000 (1) | 0.750 (1) | 0.250 (1) | 0.375 (1) |
| multi_ro | Retrieval + Generation | 10 | R4 | global.openai.gpt-6-luna | 50 | 0.715 (50) | 0.918 (50) | 0.922 (50) | 0.954 (50) | 0.939 (50) | 0.906 (50) | 0.903 (50) |
| multi_ro | Retrieval + Generation | 5 | R3 | global.openai.gpt-6-luna | 1 | 0.950 (1) | 0.500 (1) | 1.000 (1) | 1.000 (1) | 1.000 (1) | 0.250 (1) | 0.400 (1) |
| multi_ro | Retrieval + Generation | 5 | R4 | global.openai.gpt-6-luna | 50 | 0.769 (50) | 0.865 (50) | 0.932 (50) | 0.936 (50) | 0.956 (50) | 0.889 (50) | 0.910 (50) |
| multi_ro | Retriever | 10 | R3 | — | 1 | 0.745 (1) | 0.500 (1) | — | — | — | — | — |
| multi_ro | Retriever | 10 | R4 | — | 50 | 0.715 (50) | 0.918 (50) | — | — | — | — | — |
| multi_ro | Retriever | 5 | R3 | — | 1 | 0.950 (1) | 0.500 (1) | — | — | — | — | — |
| multi_ro | Retriever | 5 | R4 | — | 50 | 0.769 (50) | 0.865 (50) | — | — | — | — | — |

## Настройки

- **R1** `{"gold_strategy": "semantic_080"}`
- **R2** `{"candidate_depth": 20, "dimensions": 1536, "embedding_model": "eu.cohere.embed-v4:0", "method": "hybrid_stanza_llm", "per_subquestion": 5, "pipeline": "standard", "rerank_mode": "on", "reranker": "cohere", "strategy": "semantic_080"}`
- **R3** `{"candidate_depth": 20, "dimensions": 1536, "embedding_model": "eu.cohere.embed-v4:0", "method": "hybrid_stanza_llm", "per_subquestion": 5, "pipeline": "decomposed", "rerank_mode": "on", "reranker": "bge", "strategy": "semantic_080"}`
- **R4** `{"candidate_depth": 20, "dimensions": 1536, "embedding_model": "eu.cohere.embed-v4:0", "method": "hybrid_stanza_llm", "per_subquestion": 5, "pipeline": "decomposed", "rerank_mode": "on", "reranker": "cohere", "strategy": "semantic_080"}`

Полные сведения о судье и версии оценки находятся в comparison.csv.
Старые прогоны без однозначной связи с конфигурацией исключены.

## Retrieval по размеченным фрагментам

Локальная проверка покрытия эталонных фрагментов по ID и тексту. Hit требует хотя бы один фрагмент, Complete требует все. Это отдельные метрики.

| Набор | Top-K | Настройки | n | Hit | Complete |
|---|---:|---|---:|---:|---:|
| multi | 5 | `{"candidate_limit": 20, "collection": "chunks_bedrock_cohere_v4", "dimensions": 1536, "embedding_model": "eu.cohere.embed-v4:0", "method": "hybrid_stanza_llm", "qdrant_url": "http://127.0.0.1:6333", "reranker": "cohere", "rrf_k": 1}` | 50 | 0.920 | 0.380 |
| multi | 10 | `{"candidate_limit": 20, "collection": "chunks_bedrock_cohere_v4", "dimensions": 1536, "embedding_model": "eu.cohere.embed-v4:0", "method": "hybrid_stanza_llm", "qdrant_url": "http://127.0.0.1:6333", "reranker": "cohere", "rrf_k": 1}` | 50 | 0.980 | 0.680 |
| multi | 5 | `{"candidate_limit": 20, "collection": "chunks_bedrock_cohere_v4", "dimensions": 1536, "embedding_model": "eu.cohere.embed-v4:0", "method": "hybrid_stanza_llm", "qdrant_url": "http://127.0.0.1:6333", "rrf_k": 1}` | 50 | 0.840 | 0.400 |
| multi | 10 | `{"candidate_limit": 20, "collection": "chunks_bedrock_cohere_v4", "dimensions": 1536, "embedding_model": "eu.cohere.embed-v4:0", "method": "hybrid_stanza_llm", "qdrant_url": "http://127.0.0.1:6333", "rrf_k": 1}` | 50 | 0.960 | 0.600 |
