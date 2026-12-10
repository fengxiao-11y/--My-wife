#!/usr/bin/env python3
"""找镜头切点（用 PySceneDetect，比帧差稳）。

用法: python3 cuts.py 视频.mp4 [--out 文件.json]
需要: pip install scenedetect  (+ 系统库 libgl1 libglib2.0-0)
"""
import sys, json
from scenedetect import open_video, SceneManager, AdaptiveDetector

def cuts(path):
    v = open_video(path)
    sm = SceneManager()
    sm.add_detector(AdaptiveDetector())
    sm.detect_scenes(v)
    sc = sm.get_scene_list()
    return [(round(s[0].seconds, 2), round(s[1].seconds, 2)) for s in sc]

if __name__ == '__main__':
    path = sys.argv[1]
    sc = cuts(path)
    print(f'镜头 {len(sc)} 段，切点 {max(0, len(sc)-1)} 个')
    for a, b in sc:
        print(f'  {a:7.2f}s → {b:7.2f}s')
    if '--out' in sys.argv:
        json.dump(sc, open(sys.argv[sys.argv.index('--out') + 1], 'w'), ensure_ascii=False)
