#!/usr/bin/env python3
"""转写视频里的人声（faster-whisper，纯 CPU 可跑）。

用法: python3 transcribe.py 视频.mp4 [--model tiny|base|small]
注意：不走它自带的解码（跟新版 PyAV 不兼容），声音自己解码成数组再喂进去。
"""
import sys, av, numpy as np
from faster_whisper import WhisperModel

def audio16k(p, sr=16000):
    with av.open(p) as c:
        a = next(s for s in c.streams if s.type == 'audio')
        res = av.AudioResampler(format='fltp', layout='mono', rate=sr)
        out = []
        for f in c.decode(a):
            for g in res.resample(f):
                out.append(g.to_ndarray().reshape(-1))
        out.append(np.zeros(1, dtype=np.float32))
        for g in res.resample(None):
            out.append(g.to_ndarray().reshape(-1))
    return np.concatenate(out).astype(np.float32)

def main():
    path = sys.argv[1]
    name = 'tiny'
    if '--model' in sys.argv:
        name = sys.argv[sys.argv.index('--model') + 1]
    y = audio16k(path)
    print(f'音频 {len(y)/16000:.1f}s · 模型 {name}')
    m = WhisperModel(name, device='cpu', compute_type='int8')
    segs, info = m.transcribe(y, vad_filter=True, language='zh')
    for s in segs:
        print(f'{s.start:7.1f} - {s.end:7.1f}  {s.text.strip()}')

if __name__ == '__main__':
    main()
