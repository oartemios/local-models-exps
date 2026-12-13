import ast
import json
import re


def unique(pairs):
    if len(dict(pairs)) != len(pairs):
        raise ValueError("duplicate key")
    return dict(pairs)


def parse(text):
    obj = json.loads(text, object_pairs_hook=unique)
    if type(obj) is not dict:
        raise ValueError("expected object")
    return obj


def check(case, text, finish):
    if finish != "stop":
        return "truncated" if finish == "length" else "unfinished", []
    try:
        obj = parse(text)
    except (ValueError, TypeError, RecursionError):
        return "invalid_json", []
    bad = set(obj) ^ set(case.expected)
    for k in set(obj) & set(case.expected):
        if type(obj[k]) is not type(case.expected[k]) or (
                k in case.choices and obj[k] not in case.choices[k]):
            bad.add(k)
    if bad:
        return "schema", sorted(bad)
    if case.operation == "edit":
        def tree(line):
            return ast.dump(ast.parse(line.strip()))
        try:
            if tree(obj["line"]) == tree(case.expected["line"]):
                return "ok", []
        except (SyntaxError, ValueError, RecursionError):
            pass
        return "wrong", ["line"]
    wrong = [k for k, v in case.expected.items() if obj[k] != v]
    return ("wrong" if wrong else "ok"), wrong


def replay(root):
    """Audit the original long invoice independently of the generated test suite."""
    for path in sorted((root / "scripts/zoo_outputs").glob("*__ru_extract_long.txt")):
        data = parse(path.read_text(encoding="utf-8"))
        items = data["line_items"]
        correct = 0
        for i, item in enumerate(items[:24]):
            qty, price = 2 + i % 5, 149.50 + i * 23.25
            correct += (re.sub("^Артикул-", "", item["sku"]) == str(7300 + 17*i)
                        and item["qty"] == qty and item["unit_price"] == price
                        and item["total"] == qty * price)
        yield {"model": path.name.split("__")[0], "rows": len(items),
               "correct_numeric_rows_and_sku": correct, "expected_rows": 24,
               "missing_due_date": not data.get("due_date"),
               "stated": data["grand_total"], "computed": sum(x["total"] for x in items)}
