"""Pipe segments from the U-Net pipe probability by skeleton tracing (handles slanted, hand-drawn and diagonal pipes and
short pieces, which the horizontal / vertical extraction of structure.segments misses).

  mask = probability >= thr  ->  1-pixel skeleton  ->  paths between end points and junctions  ->  each path simplified
  to a polyline (Douglas-Peucker, eps px)  ->  its pieces are the segments; pieces shorter than min_len are dropped.
Lengths are in page pixels scaled to a 3300 px long side, like the rest of the pipeline.
"""
import numpy as np, cv2
from scipy import ndimage
from skimage.morphology import skeletonize

N8 = [(-1, -1), (-1, 0), (-1, 1), (0, -1), (0, 1), (1, -1), (1, 0), (1, 1)]


def trace(sk):
    """Paths (lists of (y, x)) of a skeleton, cut at end points and junctions (pixels with != 2 neighbours)."""
    H, W = sk.shape; s = sk.astype(np.uint8)
    deg = ndimage.convolve(s, np.ones((3, 3), np.uint8), mode="constant") - 1; deg[s == 0] = 0
    node = (s == 1) & (deg != 2)
    ys, xs = np.nonzero(s); on = set(zip(ys.tolist(), xs.tolist())); used = set(); paths = []
    nb = lambda p: [(p[0] + dy, p[1] + dx) for dy, dx in N8 if (p[0] + dy, p[1] + dx) in on]
    for p in zip(*np.nonzero(node)):
        p = (int(p[0]), int(p[1]))
        for q in nb(p):
            if (p, q) in used: continue
            path = [p, q]; used.add((p, q)); used.add((q, p)); prev, cur = p, q
            while not node[cur]:
                nxt = [r for r in nb(cur) if r != prev and (cur, r) not in used]
                if not nxt: break
                r = nxt[0]; used.add((cur, r)); used.add((r, cur)); path.append(r); prev, cur = cur, r
            paths.append(path)
    rest = on - {p for e in used for p in e} - set(zip(*[a.tolist() for a in np.nonzero(node)]))
    while rest:                                                   # closed loops without a node
        p = rest.pop(); path = [p]; cur = p
        while True:
            nxt = [r for r in nb(cur) if r in rest]
            if not nxt: break
            cur = nxt[0]; rest.discard(cur); path.append(cur)
        paths.append(path)
    return paths


def vectorize(g, prob, thr=128, eps=2.0, min_len=10.0, close=0):
    sc = 3300 / max(g.shape); m = prob >= thr
    if close: m = cv2.morphologyEx(m.astype(np.uint8), cv2.MORPH_CLOSE, np.ones((close, close), np.uint8)).astype(bool)
    sk = skeletonize(m); segs = []
    for path in trace(sk):
        if len(path) < 2: continue
        pts = np.array([[x, y] for y, x in path], np.int32).reshape(-1, 1, 2)
        poly = cv2.approxPolyDP(pts, eps / sc if eps / sc > 0.5 else 0.5, False).reshape(-1, 2)
        for (x0, y0), (x1, y1) in zip(poly[:-1], poly[1:]):
            if np.hypot(x1 - x0, y1 - y0) * sc >= min_len: segs.append([float(x0), float(y0), float(x1), float(y1)])
    return segs
