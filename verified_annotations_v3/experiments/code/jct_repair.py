"""Line repair guided by the junction maps of the pipe U-Net (pipe_seg.py PIPE_JCT=1: line ends, branch junctions, the
points where a pipe meets a symbol). A dangling segment end (no other segment and no symbol box within 12 px) is
extended to a junction peak ahead of it when
  - the peak scores at least TAU in its map and lies within REACH px,
  - it is ahead along the segment (cosine of the angle >= 0.9) and at most 10 px off the segment's line,
  - and ink covers at least 70 % of the gap;
a branch peak is projected onto the nearest other segment (so that topo.build makes the T junction), a symbol peak
onto the nearest symbol box. TAU and REACH are chosen on the training pages, out of fold (graph edge F1).
Added on 7 December 2026, after the test pages were scored; reported apart.

  python jct_repair.py <maps dir in WORK> <lines dir> <symbols json> <out dir> <train|test> [TAU] [REACH]
"""
import json, os, sys
import cv2, numpy as np
from multiprocessing import Pool
import cfg, contrast

TAU, REACH = 0.3, 60


def peaks(m, tau, r=5):
    """[(x, y, value)] local maxima >= tau of an 8-bit map."""
    f = m.astype(np.float32) / 255; d = cv2.dilate(f, np.ones((2 * r + 1, 2 * r + 1), np.uint8))
    ys, xs = np.where((f >= tau) & (f >= d - 1e-6)); return [(float(x), float(y), float(f[y, x])) for x, y in zip(xs, ys)]


def segd(x, y, s):
    x0, y0, x1, y1 = s[:4]; dx, dy = x1 - x0, y1 - y0; L2 = dx * dx + dy * dy
    t = 0 if L2 == 0 else max(0, min(1, ((x - x0) * dx + (y - y0) * dy) / L2)); return float(np.hypot(x - x0 - t * dx, y - y0 - t * dy)), t


def boxd(x, y, b):
    return float(np.hypot(max(b[0] - x, 0, x - b[2]), max(b[1] - y, 0, y - b[3])))


def repair(segs, boxes, J, g, tau=TAU, reach=REACH):
    """segs [[x0, y0, x1, y1]], boxes [[x0, y0, x1, y1]], J: junction image (H x W x 3, B end, G branch, R symbol)."""
    H, W = g.shape; ink = g < 160; segs = [list(map(float, s)) for s in segs]
    P = [(x, y, v, k) for k in range(3) for x, y, v in peaks(J[:, :, k], tau)]
    if not P: return segs, 0
    PX = np.array([[p[0], p[1]] for p in P]); n_ext = 0
    for i in range(len(segs)):
        for e in (0, 1):
            s = segs[i]; ex, ey = s[2 * e], s[2 * e + 1]; ox, oy = s[2 - 2 * e], s[3 - 2 * e]
            if any(j != i and segd(ex, ey, t)[0] <= 12 for j, t in enumerate(segs)) or any(boxd(ex, ey, b) <= 12 for b in boxes): continue
            L = float(np.hypot(ex - ox, ey - oy)) or 1.0; ux, uy = (ex - ox) / L, (ey - oy) / L
            d = np.hypot(PX[:, 0] - ex, PX[:, 1] - ey); best = None
            for k in np.where((d > 4) & (d <= reach))[0]:
                px, py, v, kind = P[k]; along = (px - ex) * ux + (py - ey) * uy
                if along <= 0 or along / d[k] < 0.9 or abs(-(px - ex) * uy + (py - ey) * ux) > 10: continue
                if best is None or v > best[2]: best = (px, py, v, kind)
            if best is None: continue
            px, py, v, kind = best
            if kind == 1:                       # branch: onto the nearest other segment
                c = [(segd(px, py, t)[0], j) for j, t in enumerate(segs) if j != i]
                if not c or min(c)[0] > 15: continue
                t = segs[min(c)[1]]; _, tt = segd(px, py, t); px, py = t[0] + (t[2] - t[0]) * tt, t[1] + (t[3] - t[1]) * tt
            elif kind == 2:                     # symbol: onto the nearest symbol box
                if not boxes: continue
                b = min(boxes, key=lambda b: boxd(px, py, b))
                if boxd(px, py, b) > 15: continue
                px, py = min(max(px, b[0]), b[2]), min(max(py, b[1]), b[3])
            gap = max(2, int(np.hypot(px - ex, py - ey)))
            hit = np.mean([any(0 <= int(round(ey + (py - ey) * t + o)) < H and 0 <= int(round(ex + (px - ex) * t + o)) < W and ink[int(round(ey + (py - ey) * t + o)), int(round(ex + (px - ex) * t + o))] for o in (-2, 0, 2)) for t in np.linspace(0, 1, gap)])
            if hit < 0.7: continue
            segs[i][2 * e], segs[i][2 * e + 1] = round(px, 1), round(py, 1); n_ext += 1
    return segs, n_ext


def work(a):
    n, maps, lines, symf, out, tau, reach = a
    import sys as _s; _s.path.insert(0, os.path.join(cfg.RELEASE, "experiments", "eval")); import score as S
    g = contrast.normalize(cv2.imread(f"{cfg.IMG}/{n}.png", 0))[0]; J = cv2.imread(f"{cfg.WORK}/{maps}/{n}_jct.png")
    segs = S.load_lines(S.find_file(lines, n, "lines.json")); pr = json.load(open(symf))["pages"]; boxes = [b[:4] for b in pr[n[7:] if n.startswith("pseudo_") else n]]
    segs, k = repair(segs, boxes, J, g, tau, reach)
    json.dump({"solid": segs, "dashed": []}, open(f"{out}/{n}.json", "w")); return k


if __name__ == "__main__":
    maps, lines, symf, out, which = sys.argv[1:6]; tau = float(sys.argv[6]) if len(sys.argv) > 6 else TAU; reach = float(sys.argv[7]) if len(sys.argv) > 7 else REACH
    os.makedirs(out, exist_ok=True); pages = json.load(open(cfg.SPLIT))["A_train" if which == "train" else "B_test"]
    with Pool(12) as p: r = p.map(work, [(n, maps, lines, symf, out, tau, reach) for n in pages])
    print("extended line ends:", sum(r))
