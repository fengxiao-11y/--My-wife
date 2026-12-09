#!/usr/bin/env python3
"""按切点取每个镜头的代表帧（取段中间），存全分辨率小图。

用法: python3 keyframes.py 视频.mp4 输出目录 [--gap 12]
（gap：切点太密时，两个代表帧至少隔多少帧）
"""
import sys, os, av, numpy as np

def cuts(path, k=8.0):
    c = av.open(path); st = c.streams.video[0]
    fps = float(st.average_rate) if st.average_rate else 30.0
    prev = None; i = -1; ds = []
    for f in c.decode(st):
        i += 1
        a = f.to_ndarray(format='rgb24').astype(np.int16)
        if prev is not None:
            ds.append((i, float(np.abs(a - prev).mean())))
        prev = a
    c.close()
    med = float(np.median([d for _, d in ds])) or 1.0
    return fps, [i for i, d in ds if d > med * k]

def at(path, frame_no):
    c = av.open(path); st = c.streams.video[0]
    got = None
    for i, f in enumerate(c.decode(st)):
        if i >= frame_no:
            got = f; break
    c.close()
    return got

def main():
    path = sys.argv[1]; outdir = sys.argv[2]
    gap = 12
    if '--gap' in sys.argv: gap = int(sys.argv[sys.argv.index('--gap') + 1])
    os.makedirs(outdir, exist_ok=True)
    fps, cs = cuts(path)
    bounds = [0] + cs + [10**9]
    picked = []
    for a, b in zip(bounds, bounds[1:]):
        if b - a < gap: continue
        picked.append((a + b) // 2)
    for n, fno in enumerate(picked):
        f = at(path, fno)
        if f is None: continue
        im = f.to_image()
        im.save(os.path.join(outdir, f'scene_{n:03d}_{fno/fps:06.2f}s.jpg'), quality=90)
    print(f'{len(picked)} 帧 -> {outdir}（{fps:.1f}fps，切点 {len(cs)} 个）')

if __name__ == '__main__':
    main()
