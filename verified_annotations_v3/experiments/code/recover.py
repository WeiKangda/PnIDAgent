"""Symbols recovered from the gaps of the pipe lines. The reference pipe lines stop at the symbols, and so do the lines of
the pipe U-Net: a pipe line that ends next to a candidate box with nothing else there marks a symbol the selection
dropped. A candidate of the re-scorer's pool is added to a symbol prediction when it overlaps no selected box and
  - at least two dangling line ends lie within 15 px of it and its re-scorer probability is >= t2, or
  - one dangling line end lies within 15 px of it and its probability is >= t1
(a dangling end: a segment end with no other segment and no selected box within 12 px). Candidates are taken in order
of probability. t1 and t2 are chosen on the 40 training pages, out of fold (re-scorer fold models, lines from the
out-of-fold U-Net maps); the test pages use the re-scorer trained on all 40 training pages.
Added on 7 December 2026, after the test pages were scored; reported apart.

  python recover.py grid <base> <training lines dir>                       symbol F1 on the training pages for each (t1, t2)
  python recover.py apply <base> <t1> <t2> <oof|test> <lines dir> <name>  -> results/symbol_detection/<oof|test>_predictions_<name>.json
base: a results name (results/symbol_detection/{oof,test}_predictions_<base>.json), e.g. fusion_yolo_fullext.
Re-scorer probabilities: training pages WORK/rel_runs/<REC_TAG>_fold<k>.npy (default v3_prt2cv_se), test pages
<REC_FULL>_foldfull.npy (default v3_d4).
"""
import json, os, sys
import numpy as np
import cfg
sys.path.insert(0, os.path.join(cfg.RELEASE, "experiments", "eval")); import score as S
from selfsim import f1, gt_of
import cv2

RES = os.path.join(cfg.RELEASE, "experiments", "results", "symbol_detection"); RUNS = f"{cfg.WORK}/rel_runs"
sp = json.load(open(cfg.SPLIT)); short = lambda n: n[7:] if n.startswith("pseudo_") else n
TAG, FULL = os.environ.get("REC_TAG", "v3_prt2cv_se"), os.environ.get("REC_FULL", "v3_d4")
T1 = (0.01, 0.03, 0.1, 0.3, 1.1); T2 = (0.001, 0.003, 0.01, 0.03, 0.1, 1.1)      # 1.1: off


def iou_cov(a, b):
    ix = max(0, min(a[2], b[2]) - max(a[0], b[0])); iy = max(0, min(a[3], b[3]) - max(a[1], b[1])); i = ix * iy
    A = (a[2] - a[0]) * (a[3] - a[1]); B = (b[2] - b[0]) * (b[3] - b[1])
    return i / max(1e-9, A + B - i), i / max(1e-9, min(A, B))


def boxd(x, y, b):
    return float(np.hypot(max(b[0] - x, 0, x - b[2]), max(b[1] - y, 0, y - b[3])))


def segd(x, y, s):
    x0, y0, x1, y1 = s[:4]; dx, dy = x1 - x0, y1 - y0; L2 = dx * dx + dy * dy
    t = 0 if L2 == 0 else max(0, min(1, ((x - x0) * dx + (y - y0) * dy) / L2)); return float(np.hypot(x - x0 - t * dx, y - y0 - t * dy))


def candidates(split):
    """{page: (probabilities, refined boxes)} of every candidate of the pool."""
    out = {}
    if split == "oof":
        k = 0
        while os.path.exists(f"{RUNS}/{TAG}_fold{k}.npy"):
            for n, v in np.load(f"{RUNS}/{TAG}_fold{k}.npy", allow_pickle=True).item().items():
                if n in sp["A_train"]: out[n] = v
            k += 1
    else:
        out = {n: v for n, v in np.load(f"{RUNS}/{FULL}_foldfull.npy", allow_pickle=True).item().items() if n in sp["B_test"]}
    return out


def prepare(base, segs, p, b):
    """Candidates that overlap no base box, with their number of dangling line ends, in order of probability."""
    ends = []
    for i, s in enumerate(segs):
        for x, y in ((s[0], s[1]), (s[2], s[3])):
            if any(j != i and segd(x, y, t) <= 12 for j, t in enumerate(segs)): continue
            if any(boxd(x, y, q) <= 12 for q in base): continue
            ends.append((x, y))
    C = []
    for i in np.argsort(-p):
        if p[i] < 0.001: break
        bb = list(map(float, b[i]))
        if any(max(iou_cov(bb, q)) >= 0.3 for q in base): continue
        k = sum(1 for x, y in ends if boxd(x, y, bb) <= 15)
        if k: C.append((float(p[i]), bb, k))
    return C


def recover(base, C, t1, t2):
    out = [list(q) for q in base]
    for pr, bb, k in C:
        if (k >= 2 and pr >= t2) or (k == 1 and pr >= t1):
            if any(max(iou_cov(bb, q[:4])) >= 0.3 for q in out): continue
            out.append([round(v, 1) for v in bb] + [round(pr, 4)])
    return out


def load(base, split, lines):
    B = json.load(open(f"{RES}/{split}_predictions_{base}.json"))["pages"]; CP = candidates(split); D = {}
    for n in sp["A_train" if split == "oof" else "B_test"]:
        segs = S.load_lines(S.find_file(lines, n, "lines.json")); bs = B[short(n)]; p, b = CP[n]
        D[n] = (bs, prepare([q[:4] for q in bs], segs, np.asarray(p), np.asarray(b)))
    return D


if __name__ == "__main__":
    cmd = sys.argv[1]
    if cmd == "grid":
        base, lines = sys.argv[2:4]; D = load(base, "oof", lines)
        G = {n: gt_of(n, *cv2.imread(f"{cfg.IMG}/{n}.png", 0).shape[::-1]) for n in D}
        for t1 in T1:
            print(t1, " ".join(f"{t2}:{np.mean([f1([q[:4] for q in recover(bs, C, t1, t2)], G[n]) for n, (bs, C) in D.items()]):.4f}" for t2 in T2), flush=True)
    elif cmd == "apply":
        base, t1, t2, split, lines, name = sys.argv[2], float(sys.argv[3]), float(sys.argv[4]), sys.argv[5], sys.argv[6], sys.argv[7]
        D = load(base, split, lines); meta = json.load(open(f"{RES}/{split}_predictions_{base}.json"))
        pages = {short(n): recover(bs, C, t1, t2) for n, (bs, C) in D.items()}
        added = sum(len(v) for v in pages.values()) - sum(len(bs) for bs, _ in D.values())
        json.dump({"format": meta.get("format"), "method": f"{base} plus candidates recovered at the gaps of the pipe lines (recover.py)",
                   "selection": f"t1 = {t1} (one dangling line end), t2 = {t2} (two or more), chosen on the training pages out of fold; added 7 December 2026 after the test pages were scored",
                   "pages": pages}, open(f"{RES}/{split}_predictions_{name}.json", "w"))
        print(name, split, "added", added)
