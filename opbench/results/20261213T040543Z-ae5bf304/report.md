# Проверка операций

Принято 52 из 90. Суммарное время запросов с проверкой 50.318 с. Смен модели в запросах 2.

| Операция | Модель | Принято | Медиана успешных, с | Всего с / принято |
|---|---|---:|---:|---:|
| classify | Qwen3-4B-Q4_K_M | 4/5 | 0.435 | 0.908 |
| classify | bonsai2-2b-PQ2_0 | 3/5 | 0.189 | 0.679 |
| classify | granite-3.1-1b-a400m-instruct-Q4_K_M | 3/5 | 0.191 | 0.746 |
| context | Qwen3-4B-Q4_K_M | 5/5 | 0.573 | 0.620 |
| context | bonsai2-2b-PQ2_0 | 5/5 | 0.232 | 0.257 |
| context | granite-3.1-1b-a400m-instruct-Q4_K_M | 4/5 | 0.202 | 0.263 |
| edit | Qwen3-4B-Q4_K_M | 3/5 | 0.661 | 1.116 |
| edit | bonsai2-2b-PQ2_0 | 0/5 | — | — |
| edit | granite-3.1-1b-a400m-instruct-Q4_K_M | 0/5 | — | — |
| extract | Qwen3-4B-Q4_K_M | 2/5 | 1.718 | 4.555 |
| extract | bonsai2-2b-PQ2_0 | 4/5 | 0.782 | 1.021 |
| extract | granite-3.1-1b-a400m-instruct-Q4_K_M | 1/5 | 0.364 | 1.809 |
| tool | Qwen3-4B-Q4_K_M | 5/5 | 0.756 | 0.853 |
| tool | bonsai2-2b-PQ2_0 | 4/5 | 0.356 | 0.479 |
| tool | granite-3.1-1b-a400m-instruct-Q4_K_M | 3/5 | 0.285 | 0.494 |
| verify | Qwen3-4B-Q4_K_M | 3/5 | 0.986 | 1.704 |
| verify | bonsai2-2b-PQ2_0 | 2/5 | 0.485 | 1.051 |
| verify | granite-3.1-1b-a400m-instruct-Q4_K_M | 1/5 | 0.264 | 1.126 |

## Отклонённые ответы и ошибки

- classify-3 · granite-3.1-1b-a400m-instruct-Q4_K_M · wrong category
- classify-4 · granite-3.1-1b-a400m-instruct-Q4_K_M · wrong category
- extract-0 · granite-3.1-1b-a400m-instruct-Q4_K_M · wrong deadline
- extract-1 · granite-3.1-1b-a400m-instruct-Q4_K_M · wrong amount, deadline
- extract-2 · granite-3.1-1b-a400m-instruct-Q4_K_M · wrong deadline
- extract-4 · granite-3.1-1b-a400m-instruct-Q4_K_M · wrong amount, deadline
- tool-1 · granite-3.1-1b-a400m-instruct-Q4_K_M · wrong tool
- tool-4 · granite-3.1-1b-a400m-instruct-Q4_K_M · wrong tool
- context-3 · granite-3.1-1b-a400m-instruct-Q4_K_M · wrong path
- edit-0 · granite-3.1-1b-a400m-instruct-Q4_K_M · wrong line
- edit-1 · granite-3.1-1b-a400m-instruct-Q4_K_M · wrong line
- edit-2 · granite-3.1-1b-a400m-instruct-Q4_K_M · wrong line
- edit-3 · granite-3.1-1b-a400m-instruct-Q4_K_M · wrong line
- edit-4 · granite-3.1-1b-a400m-instruct-Q4_K_M · wrong line
- verify-1 · granite-3.1-1b-a400m-instruct-Q4_K_M · wrong total
- verify-2 · granite-3.1-1b-a400m-instruct-Q4_K_M · wrong total, status
- verify-3 · granite-3.1-1b-a400m-instruct-Q4_K_M · wrong status
- verify-4 · granite-3.1-1b-a400m-instruct-Q4_K_M · wrong total
- classify-3 · bonsai2-2b-PQ2_0 · wrong category
- classify-4 · bonsai2-2b-PQ2_0 · wrong category
- extract-2 · bonsai2-2b-PQ2_0 · wrong deadline
- tool-3 · bonsai2-2b-PQ2_0 · wrong tool
- edit-0 · bonsai2-2b-PQ2_0 · wrong line
- edit-1 · bonsai2-2b-PQ2_0 · wrong line
- edit-2 · bonsai2-2b-PQ2_0 · wrong line
- edit-3 · bonsai2-2b-PQ2_0 · wrong line
- edit-4 · bonsai2-2b-PQ2_0 · wrong line
- verify-1 · bonsai2-2b-PQ2_0 · wrong total, status
- verify-2 · bonsai2-2b-PQ2_0 · wrong total, status
- verify-4 · bonsai2-2b-PQ2_0 · wrong total, status
- classify-0 · Qwen3-4B-Q4_K_M · wrong category
- extract-0 · Qwen3-4B-Q4_K_M · wrong deadline
- extract-2 · Qwen3-4B-Q4_K_M · wrong deadline
- extract-3 · Qwen3-4B-Q4_K_M · wrong deadline
- edit-3 · Qwen3-4B-Q4_K_M · wrong line
- edit-4 · Qwen3-4B-Q4_K_M · wrong line
- verify-1 · Qwen3-4B-Q4_K_M · wrong total, status
- verify-2 · Qwen3-4B-Q4_K_M · wrong total, status
