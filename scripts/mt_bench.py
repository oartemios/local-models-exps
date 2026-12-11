#!/usr/bin/env python3
"""Бенч лёгких MT-моделей (CTranslate2) + конвейер granite->MT.

  python3 scripts/mt_bench.py
"""

import json
import time
import urllib.request
from pathlib import Path

import ctranslate2
import sentencepiece as spm

ROOT = Path(__file__).resolve().parent.parent
CT2 = ROOT / "models/ct2"
ROUTER = "http://127.0.0.1:8085/v1/chat/completions"

EN_SENTS = [
    "Invoice #A-2211, issued 3 May 2026.",
    "Acme Robotics Ltd must pay 12,400 EUR for consulting by 30 June 2026.",
    "The gearbox assembly model GX-100 requires maintenance every 500 hours.",
    "Payment terms: net 30, due 12 December 2026, currency EUR.",
    "The robot accountant discovered a rounding error that saved the company.",
    "Please find attached the contract for software development services.",
]
RU_SENTS = [
    "Договор №14 от 12 марта 2026 года.",
    "ООО «Ромашка» обязуется оплатить услуги по разработке в размере 145 000 рублей не позднее 1 апреля 2026 года.",
    "Поставщик: ООО «Гелиос Автоматизация», ул. Промышленная 44, Москва.",
    "Условия оплаты: 30 дней, срок оплаты 12 декабря 2026, валюта EUR.",
    "Робот-бухгалтер нашёл ошибку округления, которая спасла компанию.",
]


class OpusMT:
    def __init__(self, path):
        self.tr = ctranslate2.Translator(str(path), device="cpu", compute_type="int8", intra_threads=4)
        self.src = spm.SentencePieceProcessor(model_file=str(path / "source.spm"))
        self.tgt = spm.SentencePieceProcessor(model_file=str(path / "target.spm"))

    def translate(self, texts):
        batch = [self.src.encode(t, out_type=str) for t in texts]
        res = self.tr.translate_batch(batch, beam_size=1)
        return [self.tgt.decode(r.hypotheses[0]) for r in res]


class NllbMT:
    def __init__(self, path):
        from transformers import AutoTokenizer
        self.tr = ctranslate2.Translator(str(path), device="cpu", compute_type="int8", intra_threads=4)
        self.tok = AutoTokenizer.from_pretrained(str(path))

    def translate(self, texts, src_lang, tgt_lang):
        self.tok.src_lang = src_lang
        ids = [self.tok.convert_ids_to_tokens(self.tok.encode(t)) for t in texts]
        bos = self.tok.convert_tokens_to_ids(tgt_lang)
        tgt_token = self.tok.convert_ids_to_tokens(bos)
        res = self.tr.translate_batch(ids, target_prefix=[[tgt_token]] * len(ids), beam_size=1)
        out = []
        for r in res:
            toks = r.hypotheses[0][1:]  # убрать языковой префикс
            out.append(self.tok.decode(self.tok.convert_tokens_to_ids(toks)))
        return out


def post_router(model, messages, max_tokens=400):
    p = {"model": model, "messages": messages, "temperature": 0, "max_tokens": max_tokens,
         "chat_template_kwargs": {"enable_thinking": False}}
    req = urllib.request.Request(ROUTER, data=json.dumps(p).encode(),
                                 headers={"Content-Type": "application/json"})
    t0 = time.monotonic()
    with urllib.request.urlopen(req, timeout=300) as r:
        b = json.load(r)
    return b["choices"][0]["message"]["content"], time.monotonic() - t0


def main():
    nllb = NllbMT(CT2 / "nllb-600m-int8")

    print("== Скорость (батч целиком) ==")
    for name, fn in [
        ("nllb en->ru", lambda: nllb.translate(EN_SENTS, "eng_Latn", "rus_Cyrl")),
        ("nllb ru->en", lambda: nllb.translate(RU_SENTS, "rus_Cyrl", "eng_Latn")),
    ]:
        fn()  # прогрев
        t0 = time.monotonic()
        for _ in range(3):
            out = fn()
        dt = (time.monotonic() - t0) / 3
        n = len(EN_SENTS) if "en->ru" in name else len(RU_SENTS)
        print(f"  {name:14s} {dt*1000:7.1f} мс/батч ({n} предл) = {n/dt:6.1f} предл/с")

    print("\n== Качество en->ru ==")
    n = nllb.translate(EN_SENTS, "eng_Latn", "rus_Cyrl")
    for i, s in enumerate(EN_SENTS):
        print(f"  EN: {s}\n  nllb: {n[i]}\n")

    print("== Качество ru->en ==")
    n = nllb.translate(RU_SENTS, "rus_Cyrl", "eng_Latn")
    for i, s in enumerate(RU_SENTS):
        print(f"  RU: {s}\n  nllb: {n[i]}\n")

    print("== Qwen3-0.6B как переводчик (через роутер) ==")
    t0 = time.monotonic()
    for s in EN_SENTS[:3]:
        c, w = post_router("Qwen3-0.6B-Q4_K_M",
                           [{"role": "user", "content": "Translate to Russian. Output only the translation.\n\n" + s}], 150)
        print(f"  {w:.1f}s: {c[:150]}")

    print("\n== Конвейер: granite(EN extract) -> MT(значения на RU) ==")
    import sys
    sys.path.insert(0, str(ROOT / "scripts"))
    import bench_spec as bs
    en_doc = (ROOT / "examples/sample_en.txt").read_text()
    p = {"model": "granite-3.1-1b-a400m-instruct-Q4_K_M",
         "messages": [{"role": "system", "content": "Extract fields from the document. If a field is missing, use an empty string."},
                      {"role": "user", "content": en_doc}],
         "temperature": 0, "max_tokens": 300,
         "response_format": {"type": "json_schema", "json_schema": {"name": "doc", "schema": bs.SHORT_SCHEMA, "strict": True}}}
    req = urllib.request.Request(ROUTER, data=json.dumps(p).encode(), headers={"Content-Type": "application/json"})
    t0 = time.monotonic()
    with urllib.request.urlopen(req, timeout=300) as r:
        extracted = json.loads(json.load(r)["choices"][0]["message"]["content"])
    t_granite = time.monotonic() - t0
    vals = [v for v in extracted.values() if isinstance(v, str) and v]
    t0 = time.monotonic()
    ru_vals = nllb.translate(vals, "eng_Latn", "rus_Cyrl")
    t_mt = time.monotonic() - t0
    it = iter(ru_vals)
    result = {k: (next(it) if isinstance(v, str) and v else v) for k, v in extracted.items()}
    print(f"  granite {t_granite:.2f}s + nllb {t_mt*1000:.0f}мс = {t_granite+t_mt:.2f}s")
    print(" ", json.dumps(result, ensure_ascii=False))


if __name__ == "__main__":
    main()