#!/usr/bin/env python3
"""Домерка: crosslingual spke/single (упал на зависании в ночной цепочке)."""
import json
import sys
from pathlib import Path

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE))
import tts_crosslingual as x  # noqa: E402

text = (HERE / 'tts_fixture_en.txt').read_text(encoding='utf-8')
prepared = x.prepare_speech_text(text)
out_dir = HERE / 'tts_outputs' / 'crosslingual-spke-single'
try:
    result = x.run('spk', 'single', [prepared], out_dir)
except Exception as exc:
    result = {'mode': 'spk', 'chunking': 'single', 'fragments': [],
              'total_wall_s': 0, 'total_audio_s': 0, 'ok': False,
              'error': f'{type(exc).__name__}: {exc}'}
path = HERE / 'tts_crosslingual_results.json'
data = json.loads(path.read_text(encoding='utf-8'))
data['runs'] = [r for r in data['runs'] if not (r['mode'] == 'spk' and r['chunking'] == 'single')]
data['runs'].append(result)
path.write_text(json.dumps(data, ensure_ascii=False, indent=2), encoding='utf-8')
print('spke/single EN:', result.get('total_wall_s'), 's, ok:', result['ok'], flush=True)