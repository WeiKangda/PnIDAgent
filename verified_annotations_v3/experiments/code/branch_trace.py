"""Missing branch lines traced from the branch map of the junction U-Net (pipe_seg.py PIPE_JCT=1). At a branch peak
(>= TAU) that lies on an extracted segment (within 6 px) and has no other segment end or segment nearby (no T yet), the
ink is followed from the peak perpendicular to that segment, on both sides, one pixel at a time (ink within 2 px of
the path, gaps of up to 3 px); the trace stops at another segment, inside a symbol box, or where the ink ends. A trace
of at least MINLEN px that ends at a segment or a symbol box (or of at least 2 x MINLEN px) is added as a segment.
TAU and MINLEN are chosen on the training pages, out of fold (graph edge F1). Added on 8 December 2026, after the test
pages were scored; reported apart.

  python branch_trace.py <jct maps dir in WORK> <lines dir> <symbols json> <out dir> <train|test> [TAU] [MINLEN]
"""
import json, os, sys
import cv2, numpy as np
from multiprocessing import Pool
import cfg, contrast
from jct_repair import peaks, segd, boxd

TAU, MINLEN = 0.5, 20


def trace(ink, x, y, dx, dy, segs, boxes, skip, maxlen=600):
    H, W = ink.shape; px, py = -dy, dx; gap = 0; last = 0
    for t in range(4, maxlen):
        cx, cy = x + dx * t, y + dy * t
        if not (0 <= cx < W and 0 <= cy < H): break
        hit = any(0 <= int(round(cy + py * o)) < H and 0 <= int(round(cx + px * o)) < W and ink[int(round(cy + py * o)), int(round(cx + px * o))] for o in (-2, -1, 0, 1, 2))
        if hit: gap = 0; last = t
        else:
            gap += 1
            if gap > 3: break
        if t >= 6 and any(j != skip and segd(cx, cy, s)[0] <= 3 for j, s in enumerate(segs)): return t, "segment"
        if any(b[0] <= cx <= b[2] and b[1] <= cy <= b[3] for b in boxes): return t, "symbol"
    return last, "ink ends"


def repair(segs, boxes, J, g, tau=TAU, minlen=MINLEN):
    ink = g < 160; segs = [list(map(float, s)) for s in segs]; add = []
    for x, y, v in peaks(J[:, :, 1], tau):
        on = [(segd(x, y, s)[0], i) for i, s in enumerate(segs)]; on = [o for o in on if o[0] <= 6]
        if len(on) != 1: continue                                   # no line here, or a T / crossing already
        i = on[0][1]; s = segs[i]
        if any(j != i and min(np.hypot(t[0] - x, t[1] - y), np.hypot(t[2] - x, t[3] - y)) <= 25 for j, t in enumerate(segs + add)): continue
        L = float(np.hypot(s[2] - s[0], s[3] - s[1])) or 1.0; ux, uy = (s[2] - s[0]) / L, (s[3] - s[1]) / L
        _, tt = segd(x, y, s); bx, by = s[0] + (s[2] - s[0]) * tt, s[1] + (s[3] - s[1]) * tt
        for sg in (-1, 1):
            dx, dy = -uy * sg, ux * sg
            t, why = trace(ink, bx, by, dx, dy, segs, boxes, i)
            if (why in ("segment", "symbol") and t >= minlen) or t >= 2 * minlen:
                add.append([round(bx, 1), round(by, 1), round(bx + dx * t, 1), round(by + dy * t, 1)])
    return segs + add, len(add)


def work(a):
    n, maps, lines, symf, out, tau, minlen = a
    sys.path.insert(0, os.path.join(cfg.RELEASE, "experiments", "eval")); import score as S
    g = contrast.normalize(cv2.imread(f"{cfg.IMG}/{n}.png", 0))[0]; J = cv2.imread(f"{cfg.WORK}/{maps}/{n}_jct.png")
    segs = S.load_lines(S.find_file(lines, n, "lines.json")); pr = json.load(open(symf))["pages"]; boxes = [b[:4] for b in pr[n[7:] if n.startswith("pseudo_") else n]]
    segs, k = repair(segs, boxes, J, g, tau, minlen)
    json.dump({"solid": segs, "dashed": []}, open(f"{out}/{n}.json", "w")); return k


if __name__ == "__main__":
    maps, lines, symf, out, which = sys.argv[1:6]; tau = float(sys.argv[6]) if len(sys.argv) > 6 else TAU; minlen = float(sys.argv[7]) if len(sys.argv) > 7 else MINLEN
    os.makedirs(out, exist_ok=True); pages = json.load(open(cfg.SPLIT))["A_train" if which == "train" else "B_test"]
    with Pool(12) as p: r = p.map(work, [(n, maps, lines, symf, out, tau, minlen) for n in pages])
    print("added branch segments:", sum(r))
