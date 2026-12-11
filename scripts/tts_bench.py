#!/usr/bin/env python3
"""TTS-бенч по принципам speech-studio: холодный subprocess vs persistent worker, нарезка.

Движки и окружения берутся из speech-studio (read-only), текст режется его же
speech_text.split_speech. Замер: wall на фрагмент, длительность аудио, RTF,
время загрузки модели. Аудио для прослушивания — scripts/tts_outputs/.

Запуск: python3 scripts/tts_bench.py [--engines piper,qwen,vd] [--modes cold,warm]
        [--counts 1,2,3] [--no-single] [--fixture scripts/tts_fixture.txt]
Результаты: scripts/tts_bench_results.json
"""
import argparse
import json
import os
import select
import shutil
import subprocess
import sys
import tempfile
import time
import wave
from pathlib import Path

HERE = Path(__file__).resolve().parent
SPEECH = Path(os.environ.get('SPEECH_STUDIO', str(Path.home() / 'Development/speech-studio')))
sys.path.insert(0, str(SPEECH))
from speech_text import prepare_speech_text, split_speech  # noqa: E402
from synthetic_voice import voice_description  # noqa: E402

MLX_PY = SPEECH / '.clone-env/bin/python'
PIPER_PY = SPEECH / '.piper-env/bin/python'
F5_PY = SPEECH / '.f5-env/bin/python'
QWEN_MODEL = SPEECH / 'models/qwen3-tts-0.6b'
VD_MODEL = SPEECH / 'models/qwen3-tts-1.7b-voicedesign'
PROFILE = SPEECH / 'data/.voice-profiles/af1ad9fd99d14725bf60ba9c15e27676'  # 31-секундный профиль
F5_PROFILE = SPEECH / 'data/.voice-profiles/058182e78b824b8591a0eee3f32208b8'  # 8 с, F5 требует 2–12 с
PIPER_VOICE = SPEECH / 'voices/ru_RU-ruslan-medium.onnx'
OUTPUTS = HERE / 'tts_outputs'
QWEN_TIMEOUT = 150   # как в сервисе
PIPER_TIMEOUT = 120
F5_TIMEOUT = 600     # как в сервисе
SINGLE_TIMEOUT = 300  # одиночный длинный фрагмент: сервис бы таймаутился на 150, меряем честно


def audio_seconds(path):
    with wave.open(str(path), 'rb') as reader:
        return round(reader.getnframes() / reader.getframerate(), 3)


def run_cold(command, timeout, stdin_text=None):
    started = time.perf_counter()
    result = subprocess.run(command, input=stdin_text, capture_output=True, text=True, timeout=timeout)
    wall = time.perf_counter() - started
    if result.returncode:
        raise RuntimeError(f'exit {result.returncode}: {result.stderr[-500:]}')
    return wall


def cold_qwen(text, outdir, timeout):
    command = [str(MLX_PY), '-m', 'mlx_audio.tts.generate', '--model', str(QWEN_MODEL),
               '--text', text, '--ref_audio', str(PROFILE / 'reference.wav'),
               '--ref_text', (PROFILE / 'transcript.txt').read_text(encoding='utf-8'),
               '--lang_code', 'Russian', '--output_path', str(outdir),
               '--file_prefix', 'speech', '--join_audio']
    wall = run_cold(command, timeout)
    outputs = list(outdir.glob('speech*.wav'))
    if len(outputs) != 1:
        raise RuntimeError(f'expected 1 wav, got {len(outputs)}')
    return wall, outputs[0]


def cold_vd(text, outdir, timeout):
    output = outdir / 'speech.wav'
    request = json.dumps({'model': str(VD_MODEL), 'text': text,
                          'description': voice_description('female', 30), 'output': str(output)},
                         ensure_ascii=False)
    wall = run_cold([str(MLX_PY), str(SPEECH / 'synthetic_voice_worker.py')], timeout, request)
    if not output.is_file():
        raise RuntimeError('no audio')
    return wall, output


def cold_f5(text, outdir, timeout, profile):
    output = outdir / 'speech.wav'
    request = json.dumps({'sample': str(profile / 'reference.wav'),
                          'transcript': (profile / 'transcript.txt').read_text(encoding='utf-8'),
                          'text': text, 'output': str(output)}, ensure_ascii=False)
    wall = run_cold([str(F5_PY), str(SPEECH / 'f5_voice_worker.py')], timeout, request)
    if not output.is_file() or output.stat().st_size <= 44:
        raise RuntimeError('no audio')
    return wall, output


def cold_piper(text, outdir, timeout):
    output = outdir / 'speech.wav'
    command = [str(PIPER_PY), '-m', 'piper', '--model', str(PIPER_VOICE),
               '--output_file', str(output), '--length-scale', '1.2', '--sentence-silence', '0.45']
    wall = run_cold(command, timeout, text)
    if not output.is_file():
        raise RuntimeError('no audio')
    return wall, output


class WarmWorker:
    """Persistent worker: одна загрузка модели, запросы по JSON-lines."""

    def __init__(self, command, log_path):
        self.log = open(log_path, 'a')
        self.process = subprocess.Popen(
            command, stdin=subprocess.PIPE, stdout=subprocess.PIPE, stderr=self.log, text=True)
        ready = self._readline(600)
        if not ready.get('ready'):
            raise RuntimeError(f'worker failed to start: {ready}')
        self.load_s = ready['load_s']

    def _readline(self, timeout):
        ready, _, _ = select.select([self.process.stdout], [], [], timeout)
        if not ready:
            self.process.kill()
            raise TimeoutError(f'worker silent for {timeout}s')
        line = self.process.stdout.readline()
        if not line:
            raise RuntimeError(f'worker died, log: {self.log.name}')
        try:
            return json.loads(line)
        except json.JSONDecodeError:
            return self._readline(timeout)  # служебная строка библиотеки — пропускаем

    def generate(self, request, timeout):
        started = time.perf_counter()
        self.process.stdin.write(json.dumps(request, ensure_ascii=False) + '\n')
        self.process.stdin.flush()
        response = self._readline(timeout)
        response['wall_s'] = round(time.perf_counter() - started, 3)
        return response

    def close(self):
        try:
            self.process.stdin.close()
            self.process.wait(timeout=30)
        except Exception:
            self.process.kill()
        self.log.close()


def bench_run(engine, mode, label, chunks, run_dir, timeout, profile=PROFILE):
    run_dir.mkdir(parents=True, exist_ok=True)
    worker = None
    make_worker = None
    if mode == 'warm':
        if engine == 'f5':
            command = [str(F5_PY), str(HERE / 'f5_warm_worker.py')]
        else:
            if engine == 'qwen':
                model, worker_mode = QWEN_MODEL, 'clone'
            elif engine == 'spke':
                model, worker_mode = QWEN_MODEL, 'spk'
            else:
                model, worker_mode = VD_MODEL, 'voicedesign'
            command = [str(MLX_PY), str(HERE / 'tts_worker.py'), '--model', str(model), '--mode', worker_mode]
        make_worker = lambda: WarmWorker(command, run_dir / 'worker.log')
        worker = make_worker()
    fragments = []
    try:
        for index, chunk in enumerate(chunks):
            outdir = run_dir / f'frag-{index}'
            outdir.mkdir(exist_ok=True)
            try:
                if mode == 'cold':
                    if engine == 'qwen':
                        wall, wav = cold_qwen(chunk, outdir, timeout)
                    elif engine == 'vd':
                        wall, wav = cold_vd(chunk, outdir, timeout)
                    elif engine == 'f5':
                        wall, wav = cold_f5(chunk, outdir, timeout, profile)
                    else:
                        wall, wav = cold_piper(chunk, outdir, timeout)
                    gen_s = None
                    emb_s = None
                else:
                    request = {'id': index, 'text': chunk}
                    if engine in ('qwen', 'spke'):
                        request['output_dir'] = str(outdir)
                        request['ref_audio'] = str(PROFILE / 'reference.wav')
                        if engine == 'qwen':
                            request['ref_text'] = (PROFILE / 'transcript.txt').read_text(encoding='utf-8')
                    elif engine == 'f5':
                        request['output'] = str(outdir / 'speech.wav')
                        request['sample'] = str(profile / 'reference.wav')
                        request['transcript'] = (profile / 'transcript.txt').read_text(encoding='utf-8')
                    else:
                        request['output_dir'] = str(outdir)
                        request['instruct'] = voice_description('female', 30)
                    try:
                        response = worker.generate(request, timeout)
                    except (TimeoutError, RuntimeError, OSError) as exc:
                        print(f'  [{engine}/{mode}/{label}] worker failed ({exc}), restart + retry', flush=True)
                        try:
                            worker.close()
                        except Exception:
                            pass
                        worker = make_worker()
                        response = worker.generate(request, timeout)
                    if not response.get('ok'):
                        raise RuntimeError(response.get('error', 'worker error'))
                    wall, gen_s, wav = response['wall_s'], response['gen_s'], Path(response['file'])
                    emb_s = response.get('emb_s')
                audio_s = audio_seconds(wav)
                shutil.copy(wav, run_dir / f'{index}.wav')
                fragments.append({'chars': len(chunk), 'wall_s': round(wall, 3), 'gen_s': gen_s,
                                  'emb_s': emb_s, 'audio_s': audio_s,
                                  'rtf': round(wall / audio_s, 3) if audio_s else None})
                print(f'  [{engine}/{mode}/{label}] {index + 1}/{len(chunks)}: '
                      f'{len(chunk)} chars -> {wall:.1f}s wall, {audio_s:.1f}s audio', flush=True)
            except subprocess.TimeoutExpired:
                fragments.append({'chars': len(chunk), 'timeout': True})
                print(f'  [{engine}/{mode}/{label}] {index + 1}/{len(chunks)}: TIMEOUT {timeout}s', flush=True)
            except Exception as exc:
                fragments.append({'chars': len(chunk), 'error': str(exc)[:300]})
                print(f'  [{engine}/{mode}/{label}] {index + 1}/{len(chunks)}: ERROR {exc}', flush=True)
    finally:
        if worker:
            worker.close()
    done = [f for f in fragments if 'wall_s' in f]
    return {
        'engine': engine, 'mode': mode, 'chunking': label, 'fragments': fragments,
        'load_s': worker.load_s if worker else None,
        'total_wall_s': round(sum(f['wall_s'] for f in done), 2),
        'total_audio_s': round(sum(f['audio_s'] for f in done), 2),
        'ok': len(done) == len(chunks),
    }


def main():
    global PROFILE
    parser = argparse.ArgumentParser()
    parser.add_argument('--engines', default='piper,qwen,vd,f5,spke')
    parser.add_argument('--modes', default='cold,warm')
    parser.add_argument('--counts', default='1,2,3')
    parser.add_argument('--no-single', action='store_true', help='не мерять одиночный длинный фрагмент')
    parser.add_argument('--mid', type=int, default=0, help='доп. вариант: укрупнённая нарезка до N знаков')
    parser.add_argument('--fixture', default=str(HERE / 'tts_fixture.txt'))
    parser.add_argument('--profile', default=PROFILE.name, help='hex-id голосового профиля из speech-studio')
    parser.add_argument('--results', default=str(HERE / 'tts_bench_results.json'))
    args = parser.parse_args()

    PROFILE = SPEECH / 'data/.voice-profiles' / args.profile

    engines = args.engines.split(',')
    modes = args.modes.split(',')
    counts = [int(c) for c in args.counts.split(',')]
    text = prepare_speech_text(Path(args.fixture).read_text(encoding='utf-8'))
    transcript = (PROFILE / 'transcript.txt').read_text(encoding='utf-8')
    print(f'fixture: {len(text)} chars; profile: {PROFILE.name}; ref: {audio_seconds(PROFILE / "reference.wav")}s', flush=True)

    runs = []
    for engine in engines:
        engine_modes = ['cold'] if engine == 'piper' else (['warm'] if engine == 'spke' else modes)
        split_engine = {'piper': 'local', 'f5': 'f5'}.get(engine, 'clone')
        # F5 требует референс 2–12 с: по умолчанию берём 8-секундный профиль.
        profile = PROFILE
        if engine == 'f5' and args.profile == 'af1ad9fd99d14725bf60ba9c15e27676':
            profile = F5_PROFILE
        variants = []
        if engine == 'piper':
            variants = [('whole', split_speech(text, 'local', 1))]
        else:
            for count in counts:
                variants.append((f'c{count}', split_speech(text, split_engine, count)))
            # single для F5 не меряем: 1400+ знаков одним куском — вне режима сервиса (лимит 600)
            if not args.no_single and engine != 'f5':
                variants.append(('single', [text]))
            if args.mid and engine != 'f5':
                packed, current = [], ''
                for piece in split_speech(text, split_engine, 3):
                    if current and len(current) + 1 + len(piece) > args.mid:
                        packed.append(current)
                        current = piece
                    else:
                        current = current + ' ' + piece if current else piece
                if current:
                    packed.append(current)
                variants.append((f'mid{args.mid}', packed))
        for mode in engine_modes:
            for label, chunks in variants:
                if label == 'single':
                    timeout = SINGLE_TIMEOUT
                else:
                    timeout = {'piper': PIPER_TIMEOUT, 'f5': F5_TIMEOUT}.get(engine, QWEN_TIMEOUT)
                suffix = '' if args.profile == 'af1ad9fd99d14725bf60ba9c15e27676' else '-' + args.profile[:6]
                run_dir = OUTPUTS / f'{engine}-{mode}-{label}{suffix}'
                print(f'RUN {engine}/{mode}/{label}: {len(chunks)} chunks, timeout {timeout}s', flush=True)
                run = bench_run(engine, mode, label, chunks, run_dir, timeout, profile)
                runs.append(run)
                print(f'  total: {run["total_wall_s"]}s wall / {run["total_audio_s"]}s audio, ok={run["ok"]}', flush=True)
                Path(args.results).write_text(json.dumps(
                    {'meta': {'fixture_chars': len(text), 'profile': PROFILE.name,
                              'f5_profile': F5_PROFILE.name,
                              'qwen_model': str(QWEN_MODEL), 'vd_model': str(VD_MODEL),
                              'started': time.strftime('%Y-%m-%d %H:%M:%S')},
                     'runs': runs}, ensure_ascii=False, indent=2), encoding='utf-8')

    print('\n=== SUMMARY ===')
    print(f'{"run":24} {"chunks":>6} {"wall, s":>9} {"audio, s":>9} {"RTF":>6} {"load, s":>8}')
    for run in runs:
        name = f'{run["engine"]}/{run["mode"]}/{run["chunking"]}'
        rtf = round(run['total_wall_s'] / run['total_audio_s'], 2) if run['total_audio_s'] else '-'
        print(f'{name:24} {len(run["fragments"]):>6} {run["total_wall_s"]:>9} {run["total_audio_s"]:>9} {str(rtf):>6} {str(run["load_s"] or "-"):>8}')


if __name__ == '__main__':
    main()