# Проверка операций

Принято 52 из 90. Суммарное время запросов с проверкой 61.752 с. Смен модели в запросах 89.

| Операция | Модель | Принято | Медиана успешных, с | Всего с / принято |
|---|---|---:|---:|---:|
| classify | Qwen3-4B-Q4_K_M | 4/5 | 0.489 | 1.157 |
| classify | bonsai2-2b-PQ2_0 | 3/5 | 0.241 | 0.620 |
| classify | granite-3.1-1b-a400m-instruct-Q4_K_M | 3/5 | 0.230 | 0.642 |
| context | Qwen3-4B-Q4_K_M | 5/5 | 0.737 | 0.785 |
| context | bonsai2-2b-PQ2_0 | 5/5 | 0.287 | 0.323 |
| context | granite-3.1-1b-a400m-instruct-Q4_K_M | 4/5 | 0.262 | 0.339 |
| edit | Qwen3-4B-Q4_K_M | 3/5 | 0.851 | 1.446 |
| edit | bonsai2-2b-PQ2_0 | 0/5 | — | — |
| edit | granite-3.1-1b-a400m-instruct-Q4_K_M | 0/5 | — | — |
| extract | Qwen3-4B-Q4_K_M | 2/5 | 2.503 | 5.812 |
| extract | bonsai2-2b-PQ2_0 | 4/5 | 0.860 | 1.177 |
| extract | granite-3.1-1b-a400m-instruct-Q4_K_M | 1/5 | 0.436 | 2.072 |
| tool | Qwen3-4B-Q4_K_M | 5/5 | 1.067 | 1.146 |
| tool | bonsai2-2b-PQ2_0 | 4/5 | 0.489 | 0.606 |
| tool | granite-3.1-1b-a400m-instruct-Q4_K_M | 3/5 | 0.296 | 0.525 |
| verify | Qwen3-4B-Q4_K_M | 3/5 | 1.290 | 2.143 |
| verify | bonsai2-2b-PQ2_0 | 2/5 | 0.624 | 1.364 |
| verify | granite-3.1-1b-a400m-instruct-Q4_K_M | 1/5 | 0.330 | 1.588 |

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
