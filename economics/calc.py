#!/usr/bin/env python3
"""Экономика сервинга LLM: локалка vs Yandex Cloud vs API.

Все цены — рубли с НДС, декабрь 2026.
Запуск: python3 economics/calc.py
"""

# ---------- допущения ----------
USD = 83.0                     # курс ЦБ, ₽ за $
HOURS_MONTH = 730              # часов в месяце

# Yandex Cloud, A100 80GB (GPU 408 ₽/ч + vCPU/RAM ≈ 64 ₽/ч)
A100_ONDEMAND = 472.0          # ₽/ч за ВМ целиком
A100_SPOT = 220.0              # ₽/ч, preemptible
V100_ONDEMAND = 310.0
T4_ONDEMAND = 100.0

# Модель: Qwen3.6-35B-A3B, AWQ 4-bit, vLLM/SGLang
TOK_S_SINGLE = 140             # один поток, т/с (цель ≥70 закрыта)
TOK_S_AGG = 1500               # суммарно на A100 при concurrency 16-32
TOK_S_AGG_OPT = 2500           # оптимистично (больше батч, prefix cache)

# Yandex AI Studio, ₽ за 1M токенов
API_IN = 200.0
API_OUT = 300.0

# Локально: M1 16 GB
POWER_KW = 0.045               # Вт под нагрузкой ≈ 45 Вт
KWH = 6.5                      # ₽/кВт·ч
LOCAL_TOK_S = 65               # OLMoE / granite-3b


def per_million(price_h, tok_s):
    """₽ за 1M выходных токенов при 100% загрузке."""
    return price_h / (tok_s * 3600 / 1e6)


def main():
    print(f"Курс: {USD} ₽/$ | часов в месяце: {HOURS_MONTH}\n")

    print("1) A100 80GB, ₽ за 1M выходных токенов")
    print(f"{'загрузка':>10} {'@1500 т/с':>12} {'@2500 т/с':>12}")
    for u in (1.0, 0.5, 0.3, 0.2, 0.1):
        a = per_million(A100_ONDEMAND, TOK_S_AGG * u)
        b = per_million(A100_ONDEMAND, TOK_S_AGG_OPT * u)
        print(f"{u*100:>9.0f}% {a:>12.0f} {b:>12.0f}")
    print(f"\n  spot ({A100_SPOT} ₽/ч), 100%: "
          f"{per_million(A100_SPOT, TOK_S_AGG):.0f} ₽/1M "
          f"(30%: {per_million(A100_SPOT, TOK_S_AGG*0.3):.0f} ₽/1M)")

    print("\n2) Стоимость режимов эксплуатации (A100, 1 шт.)")
    print(f"{'режим':<22} {'₽/мес':>10} {'ёмкость, M ток/мес':>20}")
    for label, h_day in (("24/7 on-demand", 24), ("8 ч/день", 8),
                         ("2 ч/день", 2), ("24/7 spot", 24), ("2 ч/день spot", 2)):
        price = A100_SPOT if "spot" in label else A100_ONDEMAND
        hours = h_day * 30
        cost = price * hours
        cap = TOK_S_AGG * 3600 * hours / 1e6
        print(f"{label:<22} {cost:>10,.0f} {cap:>20,.0f}")

    print("\n3) Точка безубыточности vs AI Studio (300 ₽/1M out)")
    print(f"{'режим':<22} {'₽/мес':>10} {'нужно токенов/мес':>20}")
    for label, h_day in (("24/7 on-demand", 24), ("8 ч/день", 8),
                         ("2 ч/день", 2), ("24/7 spot", 24), ("2 ч/день spot", 2)):
        price = A100_SPOT if "spot" in label else A100_ONDEMAND
        cost = price * h_day * 30
        print(f"{label:<22} {cost:>10,.0f} {cost/API_OUT:>17.0f}M")

    print("\n4) Локально (M1, уже куплен): только электричество")
    local_h = POWER_KW * KWH
    print(f"  {local_h:.2f} ₽/ч -> {per_million(local_h, LOCAL_TOK_S):.1f} ₽/1M "
          f"на {LOCAL_TOK_S} т/с")
    print(f"  если купить Mac mini за 90 000 ₽ на 3 года 24/7: "
          f"{per_million(90000/(3*HOURS_MONTH*12), LOCAL_TOK_S):.1f} ₽/1M")
    print(f"  один человек на 70 т/с в облаке: {A100_ONDEMAND:.0f} ₽/ч "
          f"= {per_million(A100_ONDEMAND, 70):.0f} ₽/1M (GPU простаивает на 95%)")

    print("\n5) Какой GPU нужен для цели 70 т/с (35B-A3B, 4-bit)")
    gpus = [
        ("A100 80GB on-demand", A100_ONDEMAND, 140, 1500),
        ("A100 80GB spot", A100_SPOT, 140, 1500),
        ("V100 32GB on-demand", V100_ONDEMAND, 70, 600),
        ("V100 32GB spot", 90.0, 70, 600),
        ("T4 24GB on-demand", T4_ONDEMAND, 35, 300),
    ]
    print(f"{'вариант':<22} {'1 поток':>9} {'₽/ч':>7} {'₽/1M @100%':>12}")
    for label, price, single, agg in gpus:
        ok = "да" if single >= 70 else "нет"
        print(f"{label:<22} {single:>6} т/с {price:>7.0f} "
              f"{per_million(price, agg):>12.0f}   (70 т/с: {ok})")

    print("\n6) Сколько активных пользователей окупает GPU (20k ток/день)")
    per_user_month = 20_000 * 30 / 1e6
    print(f"  один активный пользователь: {per_user_month:.1f}M токенов/мес")
    for label, h_day in (("24/7 on-demand", 24), ("8 ч/день", 8),
                         ("2 ч/день", 2), ("2 ч/день spot", 2)):
        price = A100_SPOT if "spot" in label else A100_ONDEMAND
        cost = price * h_day * 30
        users = cost / (per_user_month * API_OUT)
        print(f"  {label:<16}: {cost:>8,.0f} ₽/мес ≈ {users:>5.0f} польз. "
              f"по цене API")


if __name__ == "__main__":
    main()