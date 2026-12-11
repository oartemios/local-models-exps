"""Persistent TTS worker for the bench: model loads once, JSON-lines requests on stdin.

Runs under speech-studio's .clone-env python. Protocol:
  startup -> {"ready": true, "load_s": ...}
  request  <- {"id": n, "text": ..., "output_dir": ..., "ref_audio": ..., "ref_text": ..., "instruct": ...}
  response -> {"id": n, "ok": true, "gen_s": ..., "audio_s": ..., "file": ...}

Generation path is identical to speech-studio's cold subprocess calls
(mlxaudio.tts.generate CLI for clone, synthetic_voice_worker for VoiceDesign),
minus process startup and model loading. All library prints go to stderr so
stdout stays a clean JSON channel.
"""
import argparse
import contextlib
import json
import sys
import time
import wave
from pathlib import Path

import mlx.core as mx
from mlx_audio.audio_io import write as audio_write
from mlx_audio.tts.generate import generate_audio
from mlx_audio.tts.utils import load_model


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument('--model', required=True)
    parser.add_argument('--mode', choices=['clone', 'voicedesign', 'spk'], default='clone')
    args = parser.parse_args()

    started = time.perf_counter()
    with contextlib.redirect_stdout(sys.stderr):
        model = load_model(args.model)
    print(json.dumps({'ready': True, 'load_s': round(time.perf_counter() - started, 2)}), flush=True)

    spk_refs = {}  # path -> (audio, embedding): «прослушивание» один раз на референс

    def spk_generate(request, outdir):
        from mlx_audio.utils import load_audio
        ref_path = request['ref_audio']
        emb_s = None
        if ref_path not in spk_refs:
            started_emb = time.perf_counter()
            ref = load_audio(ref_path, sample_rate=model.sample_rate)
            embedding = model.extract_speaker_embedding(ref)
            mx.eval(embedding)
            spk_refs[ref_path] = (ref, embedding)
            emb_s = round(time.perf_counter() - started_emb, 3)
            # Кэш эмбеддинга: модель иначе извлекает его при каждом запросе.
            model.extract_speaker_embedding = lambda audio, _e=embedding: _e
        ref, _ = spk_refs[ref_path]
        chunks = [result.audio for result in model.generate(
            text=request['text'], ref_audio=ref, lang_code=request.get('lang', 'Russian'),
            verbose=False, repetition_penalty=1.5)]  # защита от повторов, как в ICL-режиме
        if not chunks:
            raise RuntimeError('speaker-embedding generation returned no audio')
        output = outdir / 'speech.wav'
        audio_write(output, mx.concatenate(chunks, axis=0), model.sample_rate, format='wav')
        return output, emb_s

    for line in sys.stdin:
        line = line.strip()
        if not line:
            continue
        request = json.loads(line)
        outdir = Path(request['output_dir'])
        outdir.mkdir(parents=True, exist_ok=True)
        started = time.perf_counter()
        emb_s = None
        try:
            with contextlib.redirect_stdout(sys.stderr):
                if args.mode == 'clone':
                    generate_audio(
                        text=request['text'], model=model,
                        ref_audio=request['ref_audio'], ref_text=request['ref_text'],
                        lang_code=request.get('lang', 'Russian'), stt_model=None,
                        output_path=str(outdir), file_prefix='speech',
                        join_audio=True, verbose=False,
                    )
                    outputs = list(outdir.glob('speech*.wav'))
                    if len(outputs) != 1:
                        raise RuntimeError(f'expected 1 wav, got {len(outputs)}')
                    output = outputs[0]
                elif args.mode == 'spk':
                    output, emb_s = spk_generate(request, outdir)
                else:
                    mx.random.seed(42)
                    chunks = [result.audio for result in model.generate_voice_design(
                        text=request['text'], instruct=request['instruct'], language='Russian')]
                    if not chunks:
                        raise RuntimeError('VoiceDesign returned no audio')
                    output = outdir / 'speech.wav'
                    audio_write(output, mx.concatenate(chunks, axis=0), model.sample_rate, format='wav')
            with wave.open(str(output), 'rb') as reader:
                audio_s = reader.getnframes() / reader.getframerate()
            response = {'id': request['id'], 'ok': True,
                        'gen_s': round(time.perf_counter() - started, 3),
                        'audio_s': round(audio_s, 3), 'file': str(output)}
            if emb_s is not None:
                response['emb_s'] = emb_s
        except Exception as exc:  # noqa: BLE001 - report any failure to the bench
            response = {'id': request['id'], 'ok': False, 'error': f'{type(exc).__name__}: {exc}'}
        mx.clear_cache()
        print(json.dumps(response), flush=True)


if __name__ == '__main__':
    main()