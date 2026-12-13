"""Small deterministic screening set. Expected values never enter the request."""
from dataclasses import dataclass
import json


@dataclass(frozen=True)
class Case:
    id: str
    task: str
    expected: dict
    choices: dict

    @property
    def operation(self):
        return self.id.split("-")[0]

    def schema(self):
        fields = {}
        for key, value in self.expected.items():
            fields[key] = {"type": "integer" if type(value) is int else "string"}
            if key in self.choices:
                fields[key]["enum"] = self.choices[key]
        return {"type": "object", "properties": fields,
                "required": list(fields), "additionalProperties": False}

    def payload(self, model, limit):
        schema = self.schema()
        return {
            "model": model, "temperature": 0, "max_tokens": limit,
            "chat_template_kwargs": {"enable_thinking": False},
            "messages": [
                {"role": "system", "content": "Return one JSON object. Follow this schema: "
                 + json.dumps(schema, ensure_ascii=False)},
                {"role": "user", "content": self.task}],
            "response_format": {"type": "json_schema", "json_schema": {
                "name": self.operation, "schema": schema, "strict": True}},
        }


def suite():
    categories = ["bug", "feature", "billing", "account", "question"]
    for i, (request, category) in enumerate([
        ("Как перенести завершённые задачи в архив?", "question"),
        ("Списали оплату дважды за один месяц.", "billing"),
        ("После обновления экспорт создаёт пустой файл.", "bug"),
        ("Добавьте календарь встреч на неделю.", "feature"),
        ("Утратил доступ к профилю, помогите восстановить.", "account"),
    ]):
        yield Case(f"classify-{i}", "Определи тему обращения. " + request,
                   {"category": category}, {"category": categories})

    for i, (doc, number, amount, date) in enumerate([
        ("Договор №14 от 12.03.2026. Оплатить 145 000 руб. до 01.04.2026.", "14", 145000, "2026-04-01"),
        ("Акт №K-09. Аванс 300 руб. Осталось оплатить 700 руб. до 5 мая 2026.", "K-09", 700, "2026-05-05"),
        ("Заказ №007. К оплате 1 500 рублей. Дата заказа 02.03.2026.", "007", 1500, ""),
        ("До 31.12.2026 оплатите счёт №B-91 на 42 рубля.", "B-91", 42, "2026-12-31"),
        ("Счёт №38 от 10 июня 2026. До скидки 800 руб., к оплате 640 руб. Срок 12 июня 2026.", "38", 640, "2026-06-12"),
    ]):
        yield Case(f"extract-{i}", "Извлеки номер без №, остаток к оплате в рублях "
                   "и срок оплаты YYYY-MM-DD (если отсутствует, пустая строка). " + doc,
                   {"number": number, "amount": amount, "deadline": date}, {})

    for i, (request, tool, arg) in enumerate([
        ("Покажи содержимое файла src/main.py", "read", "src/main.py"),
        ("Найди все упоминания строки TaskStatus", "search", "TaskStatus"),
        ("Запусти тесты модуля reports", "test", "reports"),
        ("Покажи файлы каталога docs/api", "list", "docs/api"),
        ("Где встречается идентификатор cache_key?", "search", "cache_key"),
    ]):
        yield Case(f"tool-{i}", "Выбери инструмент и его единственный аргумент "
                   "(путь, модуль или искомый текст). " + request,
                   {"tool": tool, "arg": arg}, {"tool": ["read", "search", "list", "test"]})

    paths = ["ui/board.ts", "db/tasks.sql", "app/sync.py", "app/status.py", "tests/test_sync.py"]
    for i, (request, index) in enumerate([
        ("Поменять цвет колонки", 0), ("Добавить индекс в таблицу задач", 1),
        ("Исправить повторную отправку изменений при синхронизации", 2),
        ("Разрешить переход между статусами", 3), ("Добавить тест синхронизации", 4),
    ]):
        yield Case(f"context-{i}", "Какой файл открыть первым? " + request,
                   {"path": paths[index]}, {"path": paths})

    for i, (request, line, fixed) in enumerate([
        ("Сумма a и b", "return a - b", "return a + b"),
        ("Последний элемент", "return items[0]", "return items[-1]"),
        ("Включить 18 в допустимый возраст", "return age > 18", "return age >= 18"),
        ("Число элементов списка", "return len(xs) - 1", "return len(xs)"),
        ("Включить stop в диапазон целых с шагом 1", "return range(start, stop)", "return range(start, stop + 1)"),
    ]):
        yield Case(f"edit-{i}", f"Исправь строку Python минимальным изменением. {request}.\n{line}",
                   {"line": fixed}, {})

    for i, (rows, stated) in enumerate([
        ([29900, 51825], 81725), ([100, 250, 50], 399), ([700, 0, 7], 770),
        ([1200, 300, 150], 1650), ([123, 123, 123], 246),
    ]):
        yield Case(f"verify-{i}", f"Суммы строк в копейках {rows}. Указан итог {stated}. "
                   "Вычисли сумму строк и проверь совпадение (ok или mismatch).",
                   {"total": sum(rows), "status": "ok" if sum(rows) == stated else "mismatch"},
                   {"status": ["ok", "mismatch"]})
