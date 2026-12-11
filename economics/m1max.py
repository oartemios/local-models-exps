#!/usr/bin/env python3
"""Окупаемость M1 Max 32GB vs облачный API (Yandex AI Studio).

Сценарий: локально Qwen3-30B-A3B Q4 (~120 т/с, качество ≈ API-модели 35B-класса),
в облаке — Qwen3.6-35B (вход 200 ₽/1M, выход 300 ₽/1M).
Цены машины — допущение (вилка б/у), проверить по рынку.

  python3 economics/m1max.py
"""

KWH = 6.5            # ₽/кВт·ч
POWER_KW = 0.06      # M1 Max под нагрузкой ~60 Вт
LOCAL_TOK_S = 120    # Qwen3-30B-A3B Q4, оценка для M1 Max (100-140)
API_IN = 200.0       # ₽/1M входных
API_OUT = 300.0      # ₽/1M выходных
PRICES = [100_000, 140_000, 180_000]
RESIDUAL = 0.5       # остаточная стоимость через 3 года

# объёмы: (подпись, M выходных токенов/мес, входных на 1 выходной)
VOLUMES = [
    ("лёгкий личный (чат, извлечение)", 0.3, 3),
    ("активный личный", 1.0, 3),
    ("OpenCode-субагенты, плотно", 3.0, 5),
    ("тяжёлые агенты/батчи", 10.0, 5),
    ("малая команда/продукт", 50.0, 3),
]


def main():
    local_h = POWER_KW * KWH
    local_per_m = local_h / (LOCAL_TOK_S * 3600 / 1e6)
    print(f"Локально: {local_h:.2f} ₽/ч -> {local_per_m:.1f} ₽/1M выходных "
          f"(электричество, {LOCAL_TOK_S} т/с)\n")

    print("API-стоимость объёма (вход k×выход) и окупаемость, месяцев:")
    print(f"{'сценарий':<34} {'M out/мес':>9} {'₽/мес API':>10} "
          + "".join(f"{p//1000:>7}k₽" for p in PRICES))
    for label, out_m, k in VOLUMES:
        api_month = out_m * (API_OUT + k * API_IN)
        saving = api_month - out_m * local_per_m
        months = [p / saving if saving > 0 else float("inf") for p in PRICES]
        print(f"{label:<34} {out_m:>9.1f} {api_month:>10,.0f} "
              + "".join(f"{m:>8.0f}" for m in months))

    print("\nС учётом остаточной стоимости (продажа за 50% через 3 года):")
    for label, out_m, k in VOLUMES:
        api_month = out_m * (API_OUT + k * API_IN)
        saving = api_month - out_m * local_per_m
        months = [p * (1 - RESIDUAL) / saving if saving > 0 else float("inf")
                  for p in PRICES]
        print(f"{label:<34} " + "".join(f"{m:>8.0f}" for m in months)
              + "   (при 140k₽)")

    print("\nПорог: сколько M выходных/мес нужно для окупаемости за 24 мес")
    for p in PRICES:
        for k in (3, 5):
            need = p / 24 / (API_OUT + k * API_IN - local_per_m)
            print(f"  машина {p//1000}k₽, вход {k}:1 -> {need:.1f}M out/мес")

    print("\nЧувствительность к скорости (объём 3M out/мес, вход 5:1, 140k₽):")
    api_month = 3.0 * (API_OUT + 5 * API_IN)
    for ts in (80, 120, 150):
        lm = local_h / (ts * 3600 / 1e6)
        print(f"  {ts} т/с: электричество {lm:.1f} ₽/1M, "
              f"окупаемость {140_000/(api_month - 3*lm):.0f} мес")


if __name__ == "__main__":
    main()