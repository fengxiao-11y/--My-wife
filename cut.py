#!/usr/bin/env python3
"""找切镜头的位置：帧差 + 孤峰/密度 + A/B 分级，输出带秒。

用法: python3 cut.py 视频.mp4 [--step 1] [--top 20]
输出每个点一行：级别 帧号 秒 差分 倍数 面积%
"""
import sys, av, numpy as np

def analyse(path, step=1, thresh_ratio=3.5):
    c = av.open(path)
    st = c.streams.video[0]
    fps = float(st.average_rate) if st.average_rate else 30.0
    prev = None; i = -1; diffs = []
    for frame in c.decode(st):
        i += 1
        if i % step: continue
        a = frame.to_ndarray(format='rgb24').astype(np.int16)
        if prev is not None:
            d = np.abs(a - prev)
            diffs.append((i, float(d.mean()), float((d.max(axis=2) > 12).mean() * 100)))
        prev = a
    c.close()
    return fps, diffs

def pick(diffs, k=3.5):
    med = float(np.median([d for _, d, _ in diffs])) or 1.0
    # 候选：差分超过中位数的 k 倍，且面积 > 25%
    hits = [(i, d, ar) for i, d, ar in diffs if d > med * k and ar > 25]
    out = []
    for i, d, ar in hits:
        # 密度：1 秒（±15 帧）内 ≥3 个候选，且中间断过
        near = [x[0] for x in hits if abs(x[0] - i) <= 15]
        dense = len(near) >= 3
        if dense:
            # 密峰段内只报局部峰
            if any(abs(x[0] - i) <= 5 and x[1] > d for x in hits):
                continue
            out.append(('B', i, d, ar, med))
        else:
            out.append(('A', i, d, ar, med))
    return out, med

def main():
    path = sys.argv[1]
    step = 1; top = 300
    if '--step' in sys.argv: step = int(sys.argv[sys.argv.index('--step') + 1])
    if '--top' in sys.argv: top = int(sys.argv[sys.argv.index('--top') + 1])
    fps, diffs = analyse(path, step)
    pts, med = pick(diffs)
    A = [p for p in pts if p[0] == 'A']; B = [p for p in pts if p[0] == 'B']
    print(f'fps {fps:.1f} · 取样 {len(diffs)} · 中位差 {med:.2f} · 报 {len(pts)} 个：A {len(A)} / B {len(B)}')
    for lv, i, d, ar, _ in pts[:top]:
        print(f'[{lv}] {i:6d} 帧  {i/fps:7.2f}s  差 {d:6.2f}  ({d/med:4.0f}×)  面积 {ar:5.1f}%')

if __name__ == '__main__':
    main()
