"""Decisions for the X crossings of topo.build (connected or not), from a stricter dot test.

topo.build connects an X crossing (two pipes crossing in the middle of both) when it finds a filled dot there: the ink
along both image diagonals is clearly longer than at a plain cross. On the training pages this test was wrong for 43 of
the 100 crossings of the reference lines: the diagonals pick up nearby strokes (a jog in the pipe, an arrow head, a
hop-over arc) and they are along the pipes themselves when the pipes are slanted.

Here the ink is followed from the crossing along the two bisectors of the pipe directions (the diagonals only for
horizontal / vertical pipes) and must be contiguous: the shorter of the two runs (both sides together) divided by the
stroke thickness. A plain cross gives about 1.4 to 2.8, a filled dot more; the crossing is connected when the ratio is
>= RATIO. Chosen on the training pages (reference symbols and lines, out-of-fold lines): edge F1 of the graph 0.952 ->
0.966 on the reference lines, the same for RATIO 2.8 to 3.6; treating every plain X crossing as not connected scores the
same there, the dot test is kept for drawings that do mark junctions at crossings with a dot.

The decisions are passed to the unchanged topo.build (its `decisions` argument, the format of the human decisions):
    dec = xcross.decisions(segs, symbols, gray)              # same segs / symbols / gray as for topo.build
    nodes, edges, crossings, *_ = topo.build(segs, symbols, gray, decisions=dec)
"""
import math, os
import numpy as np
import topo

RATIO = 3.0


def directions(x, y, segs, tol=12, reach=45):
    """Unit directions of the two pipes crossing at (x, y): of the segments passing within tol whose extent (plus
    reach, for hop-over gaps bridged by topo.build) covers the point, the pair at the largest angle."""
    c = []
    for s in segs:
        L = topo.seg_len(s)
        if L < 1: continue
        t, d = topo.project((x, y), s)
        if d <= tol and -reach <= t <= L + reach: c.append(((s[2] - s[0]) / L, (s[3] - s[1]) / L))
    best, bv = None, -1.0
    for i in range(len(c)):
        for j in range(i + 1, len(c)):
            v = 1 - abs(c[i][0] * c[j][0] + c[i][1] * c[j][1])
            if v > bv: best, bv = (c[i], c[j]), v
    return best


def thickness(ink, x, y, d):
    """Median continuous ink run across the pipe of direction d, 15 to 30 px from the crossing (as topo.build)."""
    H, W = ink.shape; px, py = -d[1], d[0]; res = []
    for dd in (15, 22, 30):
        for sg in (-1, 1):
            cx, cy = x + sg * d[0] * dd, y + sg * d[1] * dd; run = 0
            for o in range(-10, 11):
                xi, yi = int(round(cx + px * o)), int(round(cy + py * o))
                if 0 <= xi < W and 0 <= yi < H and ink[yi, xi]: run += 1
            res.append(run)
    return float(np.median(res))


def dot_ratio(ink, x, y, u, v):
    """Shorter contiguous ink run along the two bisectors of u and v, over the stroke thickness; the centre may move
    up to 3 px onto the ink."""
    H, W = ink.shape
    t = max(2.0, thickness(ink, x, y, u), thickness(ink, x, y, v))
    at = lambda px, py: 0 <= int(round(px)) < W and 0 <= int(round(py)) < H and ink[int(round(py)), int(round(px))]
    bis = []
    for d in ((u[0] + v[0], u[1] + v[1]), (u[0] - v[0], u[1] - v[1])):
        n = math.hypot(*d); bis.append((d[0] / n, d[1] / n))
    def run(X, Y, d):
        tot = 0
        for sg in (-1, 1):
            k = 0
            while k < 8 * t + 10 and at(X + sg * d[0] * k, Y + sg * d[1] * k): k += 1
            tot += k
        return tot
    best = 0
    for ox in range(-3, 4):
        for oy in range(-3, 4):
            X, Y = x + ox, y + oy
            if at(X, Y): best = max(best, min(run(X, Y, bis[0]), run(X, Y, bis[1])))
    return best / t


JTAU = float(os.environ.get("XC_TAU", 0.7)); JKAP = float(os.environ.get("XC_KAP", 0.0))


def jmap_of(name, shape):
    """The branch map of the junction U-Net for page `name` (WORK/$XC_JCT/<page>_jct.png, green channel), or None."""
    d = os.environ.get("XC_JCT")
    if not d: return None
    import cv2, cfg
    J = cv2.imread(f"{cfg.WORK}/{d}/{name}_jct.png"); return J[:, :, 1] if J is not None and J.shape[:2] == shape else None


def decisions(segs, symbols, gray, jmap=None, **kw):
    """[{"x", "y", "connected"}] for every X crossing topo.build finds with these inputs (kw: its other arguments).
    jmap (third version, XC_JCT): a crossing the dot test leaves unconnected is connected when the branch map of the
    junction U-Net reaches XC_TAU within 6 px and the ink covers at least XC_KAP of the 9 x 9 window at the crossing
    (chosen on the training pages)."""
    crossings = topo.build(segs, symbols, gray, **{**kw, "decisions": []})[2]
    ink = gray < 140; raw = [s for s, _ in segs]; out = []
    for x, y, auto in crossings:
        d = directions(x, y, raw)
        con = bool(auto) if d is None else dot_ratio(ink, x, y, *d) >= RATIO
        if jmap is not None and not con:
            xi, yi = int(round(x)), int(round(y))
            b = jmap[max(0, yi - 6):yi + 7, max(0, xi - 6):xi + 7]; c = ink[max(0, yi - 4):yi + 5, max(0, xi - 4):xi + 5]
            con = b.size > 0 and b.max() / 255 >= JTAU and c.mean() >= JKAP
        out.append({"x": x, "y": y, "connected": bool(con)})
    return out
