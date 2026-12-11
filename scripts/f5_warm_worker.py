"""Persistent F5-TTS worker for the bench: RUAccent + модель загружаются один раз.

Runs under speech-studio's .f5-env python. Protocol — как у tts_worker.py:
  startup -> {"ready": true, "load_s": ...}
  request <- {"id": n, "text": ..., "sample": ..., "transcript": ..., "output": ...}
  response -> {"id": n, "ok": true, "gen_s": ..., "audio_s": ..., "file": ...}

Путь генерации идентичен f5_voice_worker.py сервиса (тот же RUAccent-фикс
token_type_ids, тот же infer с случайным seed), минус запуск процесса и загрузка.
Все библиотечные print уходят в stderr, stdout — чистый JSON-канал.
"""
import contextlib
import json
import re
import secrets
import sys
import time
import wave

MODEL_REPO = 'Misha24-10/F5-TTS_RUSSIAN'
CHECKPOINT = 'F5TTS_v1_Base_accent_tune/model_last_inference.safetensors'
VOCABULARY = 'F5TTS_v1_Base/vocab.txt'
MARKED_WORD = r'[А-Яа-яЁё]*(?:\+[аеёиоуыэюяАЕЁИОУЫЭЮЯ][А-Яа-яЁё]*)+'


def accent_text(accentizer, text):
    text = re.sub(r'([аеёиоуыэюяАЕЁИОУЫЭЮЯ])\u0301', r'+\1', text)
    return accentizer.process_all(text, skip_regex=MARKED_WORD)


def main():
    from f5_tts.api import F5TTS
    from huggingface_hub import hf_hub_download
    import numpy as np
    from ruaccent import RUAccent

    started = time.perf_counter()
    with contextlib.redirect_stdout(sys.stderr):
        accentizer = RUAccent()
        accentizer.load(omograph_model_size='turbo3.1', use_dictionary=True, tiny_mode=False)
        accent_model = accentizer.accent_model
        inputs = accent_model.tokenizer.model_input_names
        if 'token_type_ids' not in inputs and any(item.name == 'token_type_ids' for item in accent_model.session.get_inputs()):
            accent_model.tokenizer.model_input_names = [*inputs, 'token_type_ids']
        model = F5TTS(
            model='F5TTS_v1_Base',
            ckpt_file=hf_hub_download(MODEL_REPO, CHECKPOINT),
            vocab_file=hf_hub_download(MODEL_REPO, VOCABULARY),
        )
    print(json.dumps({'ready': True, 'load_s': round(time.perf_counter() - started, 2)}), flush=True)

    for line in sys.stdin:
        line = line.strip()
        if not line:
            continue
        request = json.loads(line)
        started = time.perf_counter()
        try:
            with contextlib.redirect_stdout(sys.stderr):
                text = accent_text(accentizer, request['text']).strip()
                if text and text[-1].isalnum():
                    text += '.'
                audio, _, _ = model.infer(
                    ref_file=request['sample'],
                    ref_text=accent_text(accentizer, request['transcript']),
                    gen_text=text,
                    file_wave=request['output'],
                    seed=secrets.randbits(32),
                )
            if audio is None or not audio.size or not np.isfinite(audio).all() or np.max(np.abs(audio)) < 0.001:
                raise RuntimeError('F5-TTS produced silent or invalid audio')
            with wave.open(request['output'], 'rb') as reader:
                audio_s = reader.getnframes() / reader.getframerate()
            response = {'id': request['id'], 'ok': True,
                        'gen_s': round(time.perf_counter() - started, 3),
                        'audio_s': round(audio_s, 3), 'file': request['output']}
        except Exception as exc:  # noqa: BLE001 - report any failure to the bench
            response = {'id': request['id'], 'ok': False, 'error': f'{type(exc).__name__}: {exc}'}
        print(json.dumps(response), flush=True)


if __name__ == '__main__':
    main()