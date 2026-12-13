# Проверка операций

Принято 40 из 60. Суммарное время запросов с проверкой 42.897 с. Смен модели в запросах 59.

| Операция | Модель | Принято | Медиана успешных, с | Всего с / принято |
|---|---|---:|---:|---:|
| classify | Qwen3-4B-Q4_K_M | 4/5 | 0.455 | 0.954 |
| classify | bonsai2-2b-PQ2_0 | 3/5 | 0.213 | 0.569 |
| context | Qwen3-4B-Q4_K_M | 5/5 | 0.570 | 0.616 |
| context | bonsai2-2b-PQ2_0 | 5/5 | 0.239 | 0.266 |
| edit | Qwen3-4B-Q4_K_M | 3/5 | 0.705 | 1.218 |
| edit | bonsai2-2b-PQ2_0 | 0/5 | — | — |
| extract | Qwen3-4B-Q4_K_M | 2/5 | 1.722 | 4.574 |
| extract | bonsai2-2b-PQ2_0 | 4/5 | 0.810 | 1.048 |
| tool | Qwen3-4B-Q4_K_M | 5/5 | 0.773 | 0.853 |
| tool | bonsai2-2b-PQ2_0 | 4/5 | 0.365 | 0.492 |
| verify | Qwen3-4B-Q4_K_M | 3/5 | 1.045 | 1.792 |
| verify | bonsai2-2b-PQ2_0 | 2/5 | 0.528 | 1.131 |

## Отклонённые ответы и ошибки

- classify-0 · Qwen3-4B-Q4_K_M · wrong category
- classify-3 · bonsai2-2b-PQ2_0 · wrong category
- classify-4 · bonsai2-2b-PQ2_0 · wrong category
- extract-0 · Qwen3-4B-Q4_K_M · wrong deadline
- extract-2 · bonsai2-2b-PQ2_0 · wrong deadline
- extract-2 · Qwen3-4B-Q4_K_M · wrong deadline
- extract-3 · Qwen3-4B-Q4_K_M · wrong deadline
- tool-3 · bonsai2-2b-PQ2_0 · wrong tool
- edit-0 · bonsai2-2b-PQ2_0 · wrong line
- edit-1 · bonsai2-2b-PQ2_0 · wrong line
- edit-2 · bonsai2-2b-PQ2_0 · wrong line
- edit-3 · bonsai2-2b-PQ2_0 · wrong line
- edit-3 · Qwen3-4B-Q4_K_M · wrong line
- edit-4 · bonsai2-2b-PQ2_0 · wrong line
- edit-4 · Qwen3-4B-Q4_K_M · wrong line
- verify-1 · bonsai2-2b-PQ2_0 · wrong total, status
- verify-1 · Qwen3-4B-Q4_K_M · wrong total, status
- verify-2 · bonsai2-2b-PQ2_0 · wrong total, status
- verify-2 · Qwen3-4B-Q4_K_M · wrong total, status
- verify-4 · bonsai2-2b-PQ2_0 · wrong total, status
