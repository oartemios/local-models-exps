#!/usr/bin/env python3
"""Многоголосое демо: разметка спикеров (правила + granite) → кастинг → генерация → склейка.

Этапы (воркер не знает о персонажах, разметка — отдельная текстовая задача):
  1. Сегментация: границы предложений, кавычек «», тире-реплик.
  2. Атрибуция: granite (зоопарк, EN-промпт) классифицирует каждый сегмент;
     правила — fallback. Текст не перегенерируется, только метки.
  3. Кастинг: narrator → клон-профиль, персонажи → VoiceDesign по описанию.
  4. Генерация: persistent-воркеры из tts_bench (clone + voicedesign).
  5. Склейка WAV 24 kHz с паузами (длиннее при смене спикера).

Запуск: python3 scripts/tts_multivoice.py [--dry-run] [--no-llm]
Выход: scripts/tts_outputs/multivoice/demo.wav + spans.json
"""
import argparse
import json
import re
import sys
import time
import urllib.request
import wave
from pathlib import Path

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE))
from tts_bench import (MLX_PY, QWEN_MODEL, VD_MODEL, PROFILE, WarmWorker,  # noqa: E402
                       audio_seconds, SPEECH)
sys.path.insert(0, str(SPEECH))
from speech_text import prepare_speech_text  # noqa: E402
from synthetic_voice import voice_description  # noqa: E402

ZOO_URL = 'http://127.0.0.1:8085'
GRANITE = 'granite-3.1-1b-a400m-instruct-Q4_K_M'
SPEAKERS = ('narrator', 'marina', 'brother')
CASTING = {
    'narrator': {'engine': 'clone'},
    'marina': {'engine': 'vd', 'kind': 'female', 'age': 30},
    'brother': {'engine': 'vd', 'kind': 'male', 'age': 25},
}
QUOTE = re.compile(r'«[^»]*»')
SENT_SPLIT = re.compile(r'(?<=[.!?…])\s+(?=[—«А-ЯA-Z])')
ATTRIBUTION = re.compile(
    r'(спросил\w*|сказал\w*|ответил\w*|подумал\w*|рассмеялся|прошептал\w*|крикнул\w*)'
    r'[^.!?…]{0,40}?(брат\w*|марина\w*)|(брат\w*|марина\w*)[^.!?…]{0,40}?'
    r'(спросил\w*|сказал\w*|ответил\w*|подумал\w*|рассмеялся)', re.IGNORECASE)


def segment(text):
    """Мелкие сегменты: каждый — либо речь автора, либо реплика/мысль персонажа."""
    segments = []
    for paragraph in re.split(r'\n+', text):
        paragraph = paragraph.strip()
        if not paragraph:
            continue
        position = 0
        for match in QUOTE.finditer(paragraph):
            before = paragraph[position:match.start()].strip()
            if before:
                segments.extend(SENT_SPLIT.split(before))
            segments.append(match.group(0))
            position = match.end()
        tail = paragraph[position:].strip()
        if tail:
            segments.extend(SENT_SPLIT.split(tail))
    return [s.strip() for s in segments if s.strip() and re.search(r'[А-Яа-яA-Za-z]', s)]


def rule_labels(segments):
    """Fallback-атрибуция правилами: атрибуция → narrator, реплики → персонаж."""
    labels = []
    last_speaker = 'narrator'
    for seg in segments:
        match = ATTRIBUTION.search(seg)
        if match:
            name = (match.group(2) or match.group(3) or '').lower()
            who = 'marina' if name.startswith('марин') else ('brother' if name.startswith('брат') else None)
            if seg.startswith('«') and who:
                labels.append(who)  # мысль/реплика с атрибуцией внутри кавычек
                last_speaker = who
                continue
            labels.append('narrator')  # слова автора («спросил брат») читает нарратор
            if who:
                last_speaker = who
            continue
        if seg.startswith('«') or seg.startswith('—'):
            low = seg.lower()
            if 'марин' in low:
                last_speaker = 'marina'
            elif 'брат' in low:
                last_speaker = 'brother'
            labels.append(last_speaker if last_speaker != 'narrator' else 'marina')
        else:
            labels.append('narrator')
    return labels


def dialogue_candidates(segments):
    """Индексы сегментов-реплик: структура надёжнее всего определяется правилами."""
    candidates = []
    for i, seg in enumerate(segments):
        if not (seg.startswith('—') or seg.startswith('«')):
            continue
        if seg.startswith('—') and ATTRIBUTION.search(seg) and not re.search(r'[?!]', seg):
            continue  # чистая атрибуция («— спросил брат») — слова автора
        candidates.append(i)
    return candidates


def llm_dialogue_labels(text, segments, candidates, model=GRANITE, zoo_url=ZOO_URL):
    """LLM решает только «чей это голос» для реплик, с контекстом всей страницы."""
    system = (
        'You label who speaks dialogue lines in Russian prose. '
        'Answer with JSON only: {"labels":[{"id":6,"speaker":"brother"},...]}. '
        "Allowed speakers: marina, brother, narrator. Use 'narrator' ONLY for written text "
        '(notes, signs, inscriptions), never for spoken lines. '
        'Resolve the speaker from the story context, including attribution placed after the line '
        "(e.g. '— ...? — спросил брат' means the brother speaks that line). "
        'Thoughts of a character belong to that character.')
    user = ('Story:\n' + text + '\n\nDialogue lines to label:\n'
            + '\n'.join(f'{i + 1}. {segments[i]}' for i in candidates))
    payload = json.dumps({'model': model, 'temperature': 0, 'max_tokens': 500,
                          'messages': [{'role': 'system', 'content': system},
                                       {'role': 'user', 'content': user}]}).encode()
    request = urllib.request.Request(zoo_url + '/v1/chat/completions', data=payload,
                                     headers={'Content-Type': 'application/json'})
    with urllib.request.urlopen(request, timeout=180) as response:
        content = json.load(response)['choices'][0]['message']['content']
    match = re.search(r'\{.*\}', content, re.DOTALL)
    by_id = {item['id']: item['speaker'] for item in json.loads(match.group(0))['labels']}
    return {i: by_id[i + 1] for i in candidates if i + 1 in by_id and by_id[i + 1] in SPEAKERS}


def merge_spans(segments, labels):
    spans = []
    for seg, label in zip(segments, labels):
        if spans and spans[-1]['speaker'] == label:
            spans[-1]['text'] += ' ' + seg
        else:
            spans.append({'speaker': label, 'text': seg})
    return spans


def generate(spans, out_dir):
    out_dir.mkdir(parents=True, exist_ok=True)
    clone_worker = WarmWorker(
        [str(MLX_PY), str(HERE / 'tts_worker.py'), '--model', str(QWEN_MODEL), '--mode', 'clone'],
        out_dir / 'clone-worker.log')
    vd_worker = WarmWorker(
        [str(MLX_PY), str(HERE / 'tts_worker.py'), '--model', str(VD_MODEL), '--mode', 'voicedesign'],
        out_dir / 'vd-worker.log')
    transcript = (PROFILE / 'transcript.txt').read_text(encoding='utf-8')
    try:
        for index, span in enumerate(spans):
            casting = CASTING[span['speaker']]
            frag_dir = out_dir / f'frag-{index}'
            frag_dir.mkdir(exist_ok=True)
            request = {'id': index, 'text': prepare_speech_text(span['text']), 'output_dir': str(frag_dir)}
            if casting['engine'] == 'clone':
                request['ref_audio'] = str(PROFILE / 'reference.wav')
                request['ref_text'] = transcript
                worker = clone_worker
            else:
                request['instruct'] = voice_description(casting['kind'], casting['age'])
                worker = vd_worker
            started = time.perf_counter()
            response = worker.generate(request, 300)
            if not response.get('ok'):
                raise RuntimeError(f'span {index} ({span["speaker"]}): {response.get("error")}')
            span.update({'file': response['file'], 'wall_s': response['wall_s'],
                         'audio_s': response['audio_s'], 'engine': casting['engine']})
            print(f'  [{index + 1}/{len(spans)}] {span["speaker"]:8} {len(span["text"]):4} chars '
                  f'-> {response["wall_s"]:.1f}s', flush=True)
    finally:
        clone_worker.close()
        vd_worker.close()


def assemble(spans, out_path, pause_same=0.30, pause_switch=0.55):
    params = None
    with wave.open(str(out_path), 'wb') as writer:
        previous = None
        for span in spans:
            with wave.open(span['file'], 'rb') as reader:
                current = (reader.getnchannels(), reader.getsampwidth(), reader.getframerate(), reader.getcomptype())
                if params is None:
                    params = current
                    writer.setparams(reader.getparams())
                elif current != params:
                    raise ValueError(f'несовместимые WAV: {current} != {params}')
                if previous is not None:
                    pause = pause_switch if span['speaker'] != previous else pause_same
                    writer.writeframes(b'\x00\x00' * int(params[2] * pause))
                writer.writeframes(reader.readframes(reader.getnframes()))
            previous = span['speaker']


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument('--fixture', default=str(HERE / 'tts_fixture.txt'))
    parser.add_argument('--out-dir', default=str(HERE / 'tts_outputs' / 'multivoice'))
    parser.add_argument('--dry-run', action='store_true', help='только разметка, без генерации')
    parser.add_argument('--no-llm', action='store_true', help='атрибуция только правилами')
    parser.add_argument('--model', default=GRANITE, help='модель зоопарка для атрибуции реплик')
    args = parser.parse_args()

    text = Path(args.fixture).read_text(encoding='utf-8')
    segments = segment(text)
    labels = rule_labels(segments)
    rules = list(labels)
    source = 'rules'
    if not args.no_llm:
        candidates = dialogue_candidates(segments)
        try:
            llm = llm_dialogue_labels(text, segments, candidates, model=args.model)
            for index, speaker in llm.items():
                labels[index] = speaker
            source = f'rules + {args.model} ({len(candidates)} реплик через LLM)'
        except Exception as exc:
            print(f'LLM недоступен ({exc}), fallback на правила', flush=True)
    print(f'сегментов: {len(segments)}, атрибуция: {source}')
    for i, (seg, label, rule) in enumerate(zip(segments, labels, rules)):
        mark = '' if label == rule else f'  (rules: {rule})'
        print(f'  {i + 1:2}. [{label:8}] {seg[:80]}{mark}')
    spans = merge_spans(segments, labels)
    print(f'реплик после склейки: {len(spans)}')
    if args.dry_run:
        return

    out_dir = Path(args.out_dir)
    generate(spans, out_dir)
    demo = out_dir / 'demo.wav'
    assemble(spans, demo)
    (out_dir / 'spans.json').write_text(json.dumps(spans, ensure_ascii=False, indent=2), encoding='utf-8')
    total_wall = sum(s['wall_s'] for s in spans)
    print(f'\nдемо: {demo} ({audio_seconds(demo)}s аудио, генерация {total_wall:.1f}s)')


if __name__ == '__main__':
    main()