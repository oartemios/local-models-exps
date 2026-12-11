#!/usr/bin/env python3
"""Кросс-язычной клон: RU-профиль голоса читает EN-текст (перевод NLLB).

Голосовой переводчик: RU-текст → NLLB (CT2, CPU) → TTS lang_code=English
тем же профилем голоса. Замеряет clone (ICL) и spke (speaker embedding),
нарезка c3 + single. Аудио: scripts/tts_outputs/crosslingual-*/.

Запуск: python3 scripts/tts_crosslingual.py
Результаты: scripts/tts_crosslingual_results.json
"""
import json
import shutil
import sys
import time
from pathlib import Path

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE))
from tts_bench import WarmWorker, MLX_PY, QWEN_MODEL, PROFILE, audio_seconds, SPEECH  # noqa: E402
sys.path.insert(0, str(SPEECH))
from speech_text import prepare_speech_text, split_speech  # noqa: E402


def make_en_fixture():
    out = HERE / 'tts_fixture_en.txt'
    if out.exists():
        return out.read_text(encoding='utf-8')
    from mt_bench import NllbMT, ROOT
    started = time.perf_counter()
    nllb = NllbMT(ROOT / 'models/ct2/nllb-600m-int8')
    ru = (HERE / 'tts_fixture.txt').read_text(encoding='utf-8')
    paragraphs = [p.strip() for p in ru.split('\n\n') if p.strip()]
    en = nllb.translate(paragraphs, 'rus_Cyrl', 'eng_Latn')
    text = '\n\n'.join(en)
    out.write_text(text, encoding='utf-8')
    print(f'NLLB RU->EN: {len(paragraphs)} абзацев за {time.perf_counter() - started:.1f}s', flush=True)
    return text


def run(mode, label, chunks, out_dir):
    out_dir.mkdir(parents=True, exist_ok=True)
    command = [str(MLX_PY), str(HERE / 'tts_worker.py'), '--model', str(QWEN_MODEL), '--mode', mode]
    worker = WarmWorker(command, out_dir / 'worker.log')
    transcript = (PROFILE / 'transcript.txt').read_text(encoding='utf-8')
    fragments = []
    try:
        for index, chunk in enumerate(chunks):
            frag_dir = out_dir / f'frag-{index}'
            frag_dir.mkdir(exist_ok=True)
            request = {'id': index, 'text': prepare_speech_text(chunk),
                       'output_dir': str(frag_dir), 'lang': 'English',
                       'ref_audio': str(PROFILE / 'reference.wav')}
            if mode == 'clone':
                request['ref_text'] = transcript
            try:
                response = worker.generate(request, 300)
            except (TimeoutError, RuntimeError, OSError) as exc:
                print(f'  [{mode}/{label}] worker failed ({exc}), restart + retry', flush=True)
                try:
                    worker.close()
                except Exception:
                    pass
                worker = WarmWorker(command, out_dir / 'worker.log')
                response = worker.generate(request, 300)
            if not response.get('ok'):
                fragments.append({'chars': len(chunk), 'error': response.get('error')})
                print(f'  [{mode}/{label}] {index + 1}: ERROR {response.get("error")}', flush=True)
                continue
            audio_s = audio_seconds(response['file'])
            shutil.copy(response['file'], out_dir / f'{index}.wav')
            fragments.append({'chars': len(chunk), 'wall_s': response['wall_s'],
                              'audio_s': audio_s})
            print(f'  [{mode}/{label}] {index + 1}/{len(chunks)}: {len(chunk)} chars '
                  f'-> {response["wall_s"]:.1f}s wall, {audio_s:.1f}s audio', flush=True)
    finally:
        worker.close()
    done = [f for f in fragments if 'wall_s' in f]
    return {'mode': mode, 'chunking': label, 'fragments': fragments,
            'load_s': worker.load_s,
            'total_wall_s': round(sum(f['wall_s'] for f in done), 2),
            'total_audio_s': round(sum(f['audio_s'] for f in done), 2),
            'ok': len(done) == len(chunks)}


def main():
    text = make_en_fixture()
    prepared = prepare_speech_text(text)
    print(f'EN fixture: {len(prepared)} chars', flush=True)
    variants = [('c3', split_speech(prepared, 'clone', 3)), ('single', [prepared])]
    runs = []
    for mode in ('clone', 'spk'):
        for label, chunks in variants:
            name = 'spke' if mode == 'spk' else mode
            out_dir = HERE / 'tts_outputs' / f'crosslingual-{name}-{label}'
            print(f'RUN crosslingual/{name}/{label}: {len(chunks)} chunks', flush=True)
            run_result = run(mode, label, chunks, out_dir)
            runs.append(run_result)
            print(f'  total: {run_result["total_wall_s"]}s wall / '
                  f'{run_result["total_audio_s"]}s audio, ok={run_result["ok"]}', flush=True)
            (HERE / 'tts_crosslingual_results.json').write_text(
                json.dumps({'meta': {'profile': PROFILE.name, 'lang': 'English',
                                     'fixture_chars': len(prepared)},
                            'runs': runs}, ensure_ascii=False, indent=2), encoding='utf-8')
    print('\n=== SUMMARY (RU-голос читает EN-текст) ===')
    for r in runs:
        name = 'spke' if r['mode'] == 'spk' else r['mode']
        print(f'{name}/{r["chunking"]:8} {r["total_wall_s"]:>8}s wall / '
              f'{r["total_audio_s"]:>7}s audio  ok={r["ok"]}')


if __name__ == '__main__':
    main()