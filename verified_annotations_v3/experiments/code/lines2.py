"""Pipe segments from the U-Net pipe probability, second version (chosen on the training pages, out-of-fold maps).

  1. horizontal and vertical segments (structure.segments) on the pixels with probability >= THR / 255, minimum
     length LMM px at the 3300 px scale (first version: >= 128 / 255 and 30 px);
  2. slanted segments: the skeleton of the pixels >= DTHR / 255 traced into polylines (lines_vec.vectorize); the
     pieces at 15 to 75 degrees and >= DMIN px long are added (the U-Net trained with rotated tiles finds them);
  3. isolated short pieces are dropped: shorter than PRUNE_LEN px and neither end within PRUNE_D px of another segment
     or of a symbol box (text strokes, symbol strokes and borders that the U-Net takes for pipe).
Lengths are at the 3300 px scale. Training pages, out-of-fold maps of the U-Net with rotated tiles, reference symbols:
line F1 0.781 (first version) -> 0.818, graph edge F1 0.656 -> 0.749.
"""
import os, numpy as np
from structure import segments
from lines_vec import vectorize

THR, LMM, DTHR, DMIN, PRUNE_D, PRUNE_LEN = 20, 25, 64, 40, 15, 120
THR = int(os.environ.get("LINES_THR", THR))     # LINES_THR: another threshold, e.g. 40 for the averaged maps of PIPE_TTA=8
LMM, DTHR, DMIN = (int(os.environ.get(k, v)) for k, v in (("LINES_LMM", LMM), ("LINES_DTHR", DTHR), ("LINES_DMIN", DMIN)))   # re-chosen on the training pages
PRUNE_D, PRUNE_LEN = (int(os.environ.get(k, v)) for k, v in (("LINES_PRUNE_D", PRUNE_D), ("LINES_PRUNE_LEN", PRUNE_LEN)))


def _segdist(p, s):
    a, b = np.array(s[:2], float), np.array(s[2:], float); d = b - a
    t = 0 if not d.any() else np.clip(np.dot(p - a, d) / np.dot(d, d), 0, 1)
    return np.linalg.norm(p - (a + t * d))


def _boxdist(p, b):
    return np.hypot(max(b[0] - p[0], 0, p[0] - b[2]), max(b[1] - p[1], 0, p[1] - b[3]))


def prune(segs, boxes, sc):
    d = PRUNE_D / sc; keep = []
    for i, s in enumerate(segs):
        ok = np.hypot(s[2] - s[0], s[3] - s[1]) * sc > PRUNE_LEN
        for e in (np.array(s[:2], float), np.array(s[2:], float)):
            if ok: break
            if any(_boxdist(e, b) <= d for b in boxes) or any(_segdist(e, t) <= d for j, t in enumerate(segs) if j != i): ok = True
        if ok: keep.append(s)
    return keep


def pipe_lines(g, prob, boxes):
    """g: gray page, prob: U-Net probability x 255 (uint8), boxes: symbol boxes [x0, y0, x1, y1, ...] for the pruning."""
    sc = 3300 / max(g.shape)
    Hs, Vs, _ = segments(g, sc, Lmm=LMM, ink=prob >= THR)
    segs = [[float(a), float(y), float(b), float(y)] for a, b, y, _ in Hs] + [[float(x), float(a), float(x), float(b)] for a, b, x, _ in Vs]
    for s in vectorize(g, prob, DTHR, 3.0, DMIN):
        ang = np.degrees(np.arctan2(abs(s[3] - s[1]), abs(s[2] - s[0])))
        if 15 <= ang <= 75: segs.append(s)
    return prune(segs, [b[:4] for b in boxes], sc)
