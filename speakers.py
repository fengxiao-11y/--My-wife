#!/usr/bin/env python3
"""分人：VAD 切段 → 每段算声纹 → 按相似度聚成几个人。

用法: python3 speakers.py 视频.mp4 [--thresh 0.62] [--chunk 3.0]
模型: $DSH_HOME/speaker/campplus.onnx（28MB，声纹）
      $DSH_HOME/speech-to-text/sensevoice/models/silero/silero_vad.onnx
"""
import sys, os, av, numpy as np, onnxruntime as ort

HOME = os.environ.get('DSH_HOME', '/root/.dsh')
EMB = os.path.join(HOME, 'speaker/campplus.onnx')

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

def fbank(y, n_mels=80, win=400, hop=160, nfft=512, sr=16000):
    y = y * 32768.0
    y = np.append(y[0], y[1:] - 0.97 * y[:-1])
    n = 1 + (len(y) - win) // hop
    if n <= 0: return np.zeros((1, n_mels), dtype=np.float32)
    idx = np.arange(win)[None, :] + hop * np.arange(n)[:, None]
    fr = y[idx]; fr = fr - fr.mean(axis=1, keepdims=True)
    fr = fr * np.hamming(win)[None, :]
    pw = np.abs(np.fft.rfft(fr, nfft)) ** 2

    def mel(f): return 1127.0*np.log(1.0+f/700.0)
    def imel(m): return 700.0*(np.exp(m/1127.0)-1.0)
    pts = np.linspace(mel(20.0), mel(7600.0), n_mels+2); hz = imel(pts)
    bins = np.fft.rfftfreq(nfft, 1.0/sr)
    fb = np.zeros((n_mels, len(bins)), dtype=np.float32)
    for i in range(n_mels):
        l, c_, r = hz[i], hz[i+1], hz[i+2]
        fb[i] = np.maximum(0, np.minimum((bins-l)/(c_-l+1e-9), (r-bins)/(r-c_+1e-9)))
    return np.log(np.maximum(pw @ fb.T, 1.0)).astype(np.float32)

def embed(sess, y):
    f = fbank(y)[None, :, :]                      # [1,T,80]
    name = sess.get_inputs()[0].name
    out = sess.run(None, {name: f.astype(np.float32)})[0]
    v = out.reshape(-1)
    return v / (np.linalg.norm(v) + 1e-9)

def cos(a, b): return float(a @ b)

def main():
    path = sys.argv[1]
    thresh = float(sys.argv[sys.argv.index('--thresh')+1]) if '--thresh' in sys.argv else 0.62
    chunk = float(sys.argv[sys.argv.index('--chunk')+1]) if '--chunk' in sys.argv else 3.0
    y = audio(path); sr = 16000
    sess = ort.InferenceSession(EMB, providers=['CPUExecutionProvider'])
    print(f'音频 {len(y)/sr:.1f}s · 每段 {chunk:.1f}s · 阈值 {thresh}')
    cents = []   # 每个说话人的中心向量
    for t0 in np.arange(0, len(y)/sr, chunk):
        seg = y[int(t0*sr): int((t0+chunk)*sr)]
        if len(seg) < sr*0.8: continue
        if np.sqrt((seg**2).mean()) < 0.01:      # 太静就跳过
            continue
        e = embed(sess, seg)
        if not cents:
            cents.append(e); lbl = 0
        else:
            sims = [cos(e, c) for c in cents]
            j = int(np.argmax(sims))
            if sims[j] >= thresh: lbl = j
            else: cents.append(e); lbl = len(cents)-1
        print(f'{t0:6.1f}s  说话人 {chr(65+lbl)}  (声纹数 {len(cents)})')

if __name__ == '__main__':
    main()
