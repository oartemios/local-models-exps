# Проверка операций

Принято 52 из 90. Суммарное время запросов с проверкой 159.210 с. Смен модели в запросах 89.

| Операция | Модель | Принято | Медиана успешных, с | Всего с / принято |
|---|---|---:|---:|---:|
| classify | Qwen3-4B-Q4_K_M | 4/5 | 1.847 | 2.376 |
| classify | bonsai2-2b-PQ2_0 | 3/5 | 1.022 | 1.743 |
| classify | granite-3.1-1b-a400m-instruct-Q4_K_M | 3/5 | 1.117 | 1.482 |
| context | Qwen3-4B-Q4_K_M | 5/5 | 1.989 | 2.031 |
| context | bonsai2-2b-PQ2_0 | 5/5 | 1.261 | 1.333 |
| context | granite-3.1-1b-a400m-instruct-Q4_K_M | 4/5 | 0.838 | 1.098 |
| edit | Qwen3-4B-Q4_K_M | 3/5 | 1.918 | 3.285 |
| edit | bonsai2-2b-PQ2_0 | 0/5 | — | — |
| edit | granite-3.1-1b-a400m-instruct-Q4_K_M | 0/5 | — | — |
| extract | Qwen3-4B-Q4_K_M | 2/5 | 3.318 | 8.494 |
| extract | bonsai2-2b-PQ2_0 | 4/5 | 1.858 | 2.487 |
| extract | granite-3.1-1b-a400m-instruct-Q4_K_M | 1/5 | 0.993 | 5.433 |
| tool | Qwen3-4B-Q4_K_M | 5/5 | 2.274 | 2.310 |
| tool | bonsai2-2b-PQ2_0 | 4/5 | 1.474 | 5.855 |
| tool | granite-3.1-1b-a400m-instruct-Q4_K_M | 3/5 | 1.173 | 1.822 |
| verify | Qwen3-4B-Q4_K_M | 3/5 | 2.460 | 4.312 |
| verify | bonsai2-2b-PQ2_0 | 2/5 | 1.432 | 3.696 |
| verify | granite-3.1-1b-a400m-instruct-Q4_K_M | 1/5 | 0.890 | 5.064 |

## Отклонённые ответы и ошибки

- classify-0 · Qwen3-4B-Q4_K_M · wrong category
- classify-3 · granite-3.1-1b-a400m-instruct-Q4_K_M · wrong category
- classify-3 · bonsai2-2b-PQ2_0 · wrong category
- classify-4 · granite-3.1-1b-a400m-instruct-Q4_K_M · wrong category
- classify-4 · bonsai2-2b-PQ2_0 · wrong category
- extract-0 · granite-3.1-1b-a400m-instruct-Q4_K_M · wrong deadline
- extract-0 · Qwen3-4B-Q4_K_M · wrong deadline
- extract-1 · granite-3.1-1b-a400m-instruct-Q4_K_M · wrong amount, deadline
- extract-2 · granite-3.1-1b-a400m-instruct-Q4_K_M · wrong deadline
- extract-2 · bonsai2-2b-PQ2_0 · wrong deadline
- extract-2 · Qwen3-4B-Q4_K_M · wrong deadline
- extract-3 · Qwen3-4B-Q4_K_M · wrong deadline
- extract-4 · granite-3.1-1b-a400m-instruct-Q4_K_M · wrong amount, deadline
- tool-1 · granite-3.1-1b-a400m-instruct-Q4_K_M · wrong tool
- tool-3 · bonsai2-2b-PQ2_0 · wrong tool
- tool-4 · granite-3.1-1b-a400m-instruct-Q4_K_M · wrong tool
- context-3 · granite-3.1-1b-a400m-instruct-Q4_K_M · wrong path
- edit-0 · granite-3.1-1b-a400m-instruct-Q4_K_M · wrong line
- edit-0 · bonsai2-2b-PQ2_0 · wrong line
- edit-1 · granite-3.1-1b-a400m-instruct-Q4_K_M · wrong line
- edit-1 · bonsai2-2b-PQ2_0 · wrong line
- edit-2 · granite-3.1-1b-a400m-instruct-Q4_K_M · wrong line
- edit-2 · bonsai2-2b-PQ2_0 · wrong line
- edit-3 · granite-3.1-1b-a400m-instruct-Q4_K_M · wrong line
- edit-3 · bonsai2-2b-PQ2_0 · wrong line
- edit-3 · Qwen3-4B-Q4_K_M · wrong line
- edit-4 · granite-3.1-1b-a400m-instruct-Q4_K_M · wrong line
- edit-4 · bonsai2-2b-PQ2_0 · wrong line
- edit-4 · Qwen3-4B-Q4_K_M · wrong line
- verify-1 · granite-3.1-1b-a400m-instruct-Q4_K_M · wrong total
- verify-1 · bonsai2-2b-PQ2_0 · wrong total, status
- verify-1 · Qwen3-4B-Q4_K_M · wrong total, status
- verify-2 · granite-3.1-1b-a400m-instruct-Q4_K_M · wrong total, status
- verify-2 · bonsai2-2b-PQ2_0 · wrong total, status
- verify-2 · Qwen3-4B-Q4_K_M · wrong total, status
- verify-3 · granite-3.1-1b-a400m-instruct-Q4_K_M · wrong status
- verify-4 · granite-3.1-1b-a400m-instruct-Q4_K_M · wrong total
- verify-4 · bonsai2-2b-PQ2_0 · wrong total, status
