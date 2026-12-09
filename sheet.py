#!/usr/bin/env python3
"""把一堆帧拼成看图的表。用法: python3 sheet.py 目录 输出.jpg [每行几个]"""
import sys, os, glob
from PIL import Image

def main():
    d = sys.argv[1]; out = sys.argv[2]; cols = int(sys.argv[3]) if len(sys.argv) > 3 else 4
    fs = sorted(glob.glob(os.path.join(d, '*.jpg')))
    if not fs: return print('没有图')
    ims = [Image.open(f) for f in fs]
    w, h = 320, int(320 * ims[0].size[1] / ims[0].size[0])
    rows = (len(ims) + cols - 1) // cols
    s = Image.new('RGB', (w * cols, h * rows), 'black')
    for k, im in enumerate(ims):
        s.paste(im.resize((w, h)), ((k % cols) * w, (k // cols) * h))
    s.save(out, quality=85)
    print(out, s.size, len(ims), '张')

if __name__ == '__main__':
    main()
