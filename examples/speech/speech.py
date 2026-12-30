"""Writes down what is said in your recordings. It needs Python, frugl and nothing else.

  python3 speech.py recordings/

The folder holds WAV files with 16000 samples a second, one channel and 16
bits, each at most 16 seconds long. The first run gets the model (264 MB).
"""

import array
import json
import os
import shlex
import shutil
import struct
import subprocess
import sys
import urllib.request
import wave

HERE = os.path.dirname(os.path.abspath(__file__))
# TinyASR's pack for Dutch, Swedish, Norwegian, Danish, Icelandic and Afrikaans, as it was on 30 December 2026.
PACK = ('https://huggingface.co/TelegramMessenger/TinyASR/resolve/0b8ad96c026b90e3d47e20fa2b3d7b0c87a68239'
        '/checkpoints/float32/nl-sv-no-da-is-af/')
RATE = 16000
SAMPLES = 16 * RATE  # as in speech.frugl
TURNS = 300
LANGUAGE = 0
END = 12  # the token for the end of a turn. It is no text


def here(name):
    return os.path.join(HERE, name)


def get(url, name):
    """The file `name` next to this script, from `url` the first time."""
    if not os.path.exists(here(name)):
        print(f'getting {name}', file=sys.stderr)
        urllib.request.urlretrieve(PACK + url, here(name + '.part'))
        os.replace(here(name + '.part'), here(name))
    return here(name)


def read_json(name):
    with open(get(name, name), encoding='utf-8') as f:
        return json.load(f)


def sound(path):
    """The samples from -1 to 1, with silence behind them up to 16 seconds."""
    try:
        with wave.open(path) as w:
            fits = (w.getframerate(), w.getnchannels(), w.getsampwidth()) == (RATE, 1, 2)
            x = array.array('h', w.readframes(w.getnframes()) if fits else b'')
    except (wave.Error, EOFError):
        fits = False
    if not fits:
        sys.exit(f'{path}: it needs 16000 samples a second, one channel and 16 bits. Write:\n'
                 f'  ffmpeg -i {shlex.quote(path)} -ar 16000 -ac 1 -sample_fmt s16 new.wav')
    if sys.byteorder == 'big':
        x.byteswap()
    if len(x) > SAMPLES:
        sys.exit(f'{path}: it takes {len(x) / RATE:.1f} seconds. Cut it in parts of at most 16')
    return array.array('f', [v / 32768 for v in x] + [0.0] * (SAMPLES - len(x)))


def save(path, columns):
    """A safetensors file: the sizes of all columns as JSON, then their numbers."""
    head, at = {}, 0
    for name, (shape, data) in columns.items():
        size = len(data) * data.itemsize
        head[name] = {'dtype': 'F32', 'shape': shape, 'data_offsets': [at, at + size]}
        at += size
    head = json.dumps(head).encode()
    head += b' ' * (-len(head) % 8)
    with open(path, 'wb') as f:
        f.write(struct.pack('<Q', len(head)) + head)
        for _, data in columns.values():
            data.tofile(f)


def main(folder):
    if not shutil.which('frugl'):
        sys.exit('it needs frugl: brew install ambujone/tap/frugl')
    names = sorted(n for n in os.listdir(folder) if n.lower().endswith('.wav'))
    if not names:
        sys.exit(f'{folder}: it has no WAV files')
    pieces, config = read_json('tokens.json'), read_json('config.json')['text_config']
    # Letters that only other languages of the pack write, such as å.
    mine = config.get(f'lang.{LANGUAGE}.own', '')
    others = {c for k, v in config.items() if k.endswith('.own') for c in v} - set(mine)
    allowed = array.array('f', [0.0 if set(p) & others else 1.0 for p in pieces])

    waves = array.array('f')
    for name in names:
        waves += sound(os.path.join(folder, name))
    n = len(names)
    save(here('clips.safetensors'), {
        'wave': ([n, SAMPLES], waves),
        'allowed': ([n, len(pieces)], allowed * n),
        'tokens': ([n, TURNS], array.array('f', [0.0]) * (n * TURNS))})
    model = get('model.dequantized.safetensors', 'model.safetensors')
    subprocess.run(['frugl', 'predict', here('speech.frugl'), '--load', model, here('clips.safetensors'),
                    '-o', here('text.safetensors')], check=True, stdout=subprocess.DEVNULL)

    with open(here('text.safetensors'), 'rb') as f:
        f.seek(struct.unpack('<Q', f.read(8))[0], 1)
        tokens = array.array('f', f.read())
    for i, name in enumerate(names):
        text = ''.join(pieces[int(t)] for t in tokens[i * TURNS:(i + 1) * TURNS] if t not in (0, END))
        print(f"{name}: {text.replace('▁', ' ').strip()}")


if __name__ == '__main__':
    if len(sys.argv) != 2 or not os.path.isdir(sys.argv[1]):
        sys.exit(__doc__)
    main(sys.argv[1])
