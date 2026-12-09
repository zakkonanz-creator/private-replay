#!/usr/bin/env python3
"""Linux twin of ocr.swift: RapidOCR, on-device. Same output as the Vision helper.

    python3 ocr_rapid.py [--fast] a.png b.png ...
    -> one JSON line per image: {"path": .., "text": "a | b", "boxes": [[text, x, y, w, h], ...]}

Boxes are normalised with the origin at the BOTTOM-left, like macOS Vision.
--fast is for small crops (name labels, QA crops): RapidOCR's default detector scales an image UP
until its short side is 736 px, so an 840x80 crop becomes ~7700x736 and takes over a second. With
--fast the long side is capped at 960 (no upscaling) and the angle classifier is off: about 20x
faster on crops, same text.

Works with the `rapidocr` package (v2+) or the older `rapidocr_onnxruntime`.
"""
import json
import sys

from PIL import Image

args = sys.argv[1:]
fast = "--fast" in args
paths = [a for a in args if a != "--fast"]

try:
    from rapidocr import RapidOCR
    params = {"Global.log_level": "error"}
    if fast:
        params.update({"Global.use_cls": False, "Det.limit_type": "max", "Det.limit_side_len": 960,
                       "EngineConfig.onnxruntime.intra_op_num_threads": 4,
                       "EngineConfig.onnxruntime.inter_op_num_threads": 1})
    try:
        eng = RapidOCR(params=params)
    except TypeError:
        eng = RapidOCR()
    NEW = True
except ImportError:
    from rapidocr_onnxruntime import RapidOCR
    try:
        eng = RapidOCR(det_limit_type="max", det_limit_side_len=960, use_cls=False) if fast else RapidOCR()
    except TypeError:
        eng = RapidOCR()
    NEW = False


def rows_of(path):
    if NEW:
        r = eng(path)
        return list(zip(r.txts or (), r.boxes if r.boxes is not None else ()))
    result, _ = eng(path)
    return [(t, quad) for quad, t, _score in (result or [])]


for path in paths:
    text, boxes = "", []
    try:
        W, H = Image.open(path).size
        rows = rows_of(path)
        rows.sort(key=lambda tb: (min(p[1] for p in tb[1]), min(p[0] for p in tb[1])))
        for t, quad in rows:
            xs, ys = [float(p[0]) for p in quad], [float(p[1]) for p in quad]
            x0, x1, y0, y1 = min(xs), max(xs), min(ys), max(ys)
            boxes.append([str(t), x0 / W, 1 - y1 / H, (x1 - x0) / W, (y1 - y0) / H])
        text = " | ".join(str(t) for t, _ in rows)
    except Exception as e:  # noqa: BLE001  unreadable = empty text. The label and QA steps treat that as unsure
        print(f"ocr_rapid: {path}: {e}", file=sys.stderr)
    print(json.dumps({"path": path, "text": text, "boxes": boxes}), flush=True)
