#!/usr/bin/env python3
"""听语气：分段跑 SenseVoice，给出每段的文字 + 情绪标签（七类）+ 声音事件。

用法: python3 tone.py 视频.mp4 [--chunk 6]
模型：$DSH_HOME/speech-to-text/sensevoice/models/sensevoice-onnx
"""
import sys, os, av, numpy as np, onnxruntime as ort

HOME = os.environ.get('DSH_HOME', '/root/.dsh')
D = os.path.join(HOME, 'speech-to-text/sensevoice/models/sensevoice-onnx')
MODEL, TOK = os.path.join(D, 'model.int8.onnx'), os.path.join(D, 'tokens.txt')

def audio(path, sr=16000):
    with av.open(path) as c:
        a = next(s for s in c.streams if s.type == 'audio')
        res = av.AudioResampler(format='fltp', layout='mono', rate=sr)
        out = []
        for f in c.decode(a):
            for g in res.resample(f): out.append(g.to_ndarray().reshape(-1))
        out.append(np.zeros(1, dtype=np.float32))
        for g in res.resample(None): out.append(g.to_ndarray().reshape(-1))
    return np.concatenate(out).astype(np.float32)

def mel(f): return 1127.0 * np.log(1.0 + f / 700.0)
def imel(m): return 700.0 * (np.exp(m / 1127.0) - 1.0)

def fbank(y, n_mels=80, low=20.0, high=7600.0, win=400, hop=160, nfft=512, sr=16000):
    y = y * 32768.0
    y = np.append(y[0], y[1:] - 0.97 * y[:-1])
    n = 1 + (len(y) - win) // hop
    if n <= 0: return np.zeros((1, n_mels), dtype=np.float32)
    idx = np.arange(win)[None, :] + hop * np.arange(n)[:, None]
    fr = y[idx]
    fr = fr - fr.mean(axis=1, keepdims=True)
    fr = fr * np.hamming(win)[None, :]
    sp = np.fft.rfft(fr, nfft)
    pw = sp.real ** 2 + sp.imag ** 2
    pts = np.linspace(mel(low), mel(high), n_mels + 2)
    hz = imel(pts)
    bins = np.fft.rfftfreq(nfft, 1.0 / sr)
    fb = np.zeros((n_mels, len(bins)), dtype=np.float32)
    for i in range(n_mels):
        l, c_, r = hz[i], hz[i + 1], hz[i + 2]
        fb[i] = np.maximum(0, np.minimum((bins - l) / (c_ - l + 1e-9), (r - bins) / (r - c_ + 1e-9)))
    return np.log(np.maximum(pw @ fb.T, 1.0)).astype(np.float32)

def lfr(x, m=7, n=6):
    T = x.shape[0]; T2 = int(np.ceil(T / n))
    pad = np.vstack([x[0][None, :].repeat((m - 1) // 2, 0), x, x[-1][None, :].repeat((m - 1) // 2, 0)])
    out = np.zeros((T2, x.shape[1] * m), dtype=np.float32)
    for i in range(T2):
        s = i * n
        out[i] = pad[s:s + m].reshape(-1)
    return out

def tokens():
    t = {}
    for line in open(TOK, encoding='utf-8'):
        p = line.rstrip('\n').split(' ')
        if len(p) >= 2: t[int(p[-1])] = p[0]
    return t

def main():
    path = sys.argv[1]
    chunk = float(sys.argv[sys.argv.index('--chunk') + 1]) if '--chunk' in sys.argv else 6.0
    so = ort.InferenceSession(MODEL, providers=['CPUExecutionProvider'])
    tk = tokens()
    y = audio(path)
    print(f'音频 {len(y)/16000:.1f}s · 每段 {chunk:.0f}s')
    for t0 in np.arange(0, len(y) / 16000, chunk):
        seg = y[int(t0 * 16000): int((t0 + chunk) * 16000)]
        if len(seg) < 16000 * 0.5: continue
        x = lfr(fbank(seg))
        out = so.run(None, {'x': x[None, :, :], 'x_length': np.array([x.shape[0]], dtype=np.int32),
                            'language': np.array([0], dtype=np.int32), 'text_norm': np.array([15], dtype=np.int32)})[0]
        hyp = out[0].argmax(-1); keep = []; prev = -1
        for i in hyp:
            if i != prev and i != 0: keep.append(int(i))
            prev = i
        labels = [tk.get(i, '') for i in keep if tk.get(i, '').startswith('<|')]
        text = ''.join(tk.get(i, '') for i in keep if not tk.get(i, '').startswith('<|'))
        emo = next((l.strip('<|>') for l in labels if l.strip('<|>') in
                    ('HAPPY', 'SAD', 'ANGRY', 'NEUTRAL', 'FEARFUL', 'DISGUSTED', 'SURPRISED', 'EMO_UNKNOWN')), '?')
        print(f'{t0:6.1f}s  [{emo:12s}] {text[:40]}')

if __name__ == '__main__':
    main()
