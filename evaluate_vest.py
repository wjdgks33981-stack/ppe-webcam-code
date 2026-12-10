"""Evaluate the unpublished vest candidate and recorded baseline on held-out groups."""
import argparse
from collections import Counter
import json
from pathlib import Path

import cv2
import numpy as np
from ultralytics import YOLO

ROOT = Path(__file__).resolve().parent


def iou(a, b):
    wh = np.maximum(np.minimum(a[2:4], b[2:4]) - np.maximum(a[:2], b[:2]), 0)
    area = np.prod(wh)
    return area / max(1, np.prod(a[2:4] - a[:2]) + np.prod(b[2:4] - b[:2]) - area)


def count(predictions, targets, counts):
    remaining = list(targets)
    for box in sorted(predictions, key=lambda b: -b[4]):
        score, index = max(((iou(box, ref), j) for j, (_, ref) in enumerate(remaining)), default=(0, None))
        if score >= .5:
            kind, _ = remaining.pop(index)
            counts['matched_' + kind] += 1
        else:
            counts['unmatched_boxes'] += 1
    for kind, _ in remaining:
        counts['missed_' + kind] += 1


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument('--confidence', type=float, default=.5)
    args = parser.parse_args()
    model = YOLO(str(ROOT / 'work/vest-training/run/weights/best.pt'))
    rows = json.loads((ROOT / 'work/vest-base.json').read_text())
    stats = {'previous': Counter(), 'candidate_only': Counter()}
    for row in rows:
        if row['name'][:3] not in {'B15','B19','B20','B10'}:
            continue
        src = ROOT / row['path'].replace(chr(92), '/')
        frame = cv2.imdecode(np.fromfile(src, np.uint8), cv2.IMREAD_COLOR)
        h, w = frame.shape[:2]
        scale = 640 / max(h,w)
        nw, nh = round(w*scale),round(h*scale)
        left,top = (640-nw)//2,(640-nh)//2
        canvas = np.full((640,640,3),114,np.uint8)
        canvas[top:top+nh,left:left+nw] = cv2.resize(frame,(nw,nh))
        result = model.predict(canvas, imgsz=640, conf=args.confidence, device='cpu',verbose=False)[0]
        refs = [(s or 'unknown',np.asarray(b)) for k,s,b in row['ref'] if k=='vest']
        count([np.asarray(b) for b in row['old'] if b[5]==1],refs,stats['previous'])
        count(result.boxes.data.cpu().numpy(),refs,stats['candidate_only'])
    print(json.dumps(stats, indent=2))


if __name__ == '__main__':
    main()
