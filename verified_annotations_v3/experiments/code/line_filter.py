"""A second stage for the pipe lines: a classifier that drops extracted segments which are not pipes (title-block and
border lines, edges of text and equipment boxes, underlines, actuator stems). Most false line ends and false junctions
of the graph come from such segments (training pages, out of fold, reference symbols: 500 false line ends, 270 of them on
lines that are not in the reference).

Features of a segment: length and direction; the U-Net probability along it; ink darkness, continuity and thickness
(relative to the page); distance to the page border; its relation to the symbol boxes (inside, on a box edge, ends
touching a box); text (inside a text box, underline of a text box); how many segments meet each end, cross it, or run
parallel next to it (tables, boxes).
Label: the segment lies on the reference pipe lines (`gt_lines/`, 8 px) over at least half of its length.
Model: gradient-boosted trees (scikit-learn), out of fold on the training pages over the 4 detector folds
(detectors_4folds.json); the threshold is chosen on the training pages (graph edge F1, out of fold); the test pages take
the model trained on all 40 training pages.
Added on 7 December 2026, after the test pages were scored; reported apart.

  python line_filter.py feats <lines dir> <symbols json> <train|test> <out.pkl>   features of every segment
  python line_filter.py cv <train feats.pkl> <out.pkl>                            out-of-fold probabilities
  python line_filter.py apply <feats.pkl> <probs.pkl or model> <thr> <lines dir> <out dir>
"""
import glob, json, os, pickle, sys
import cv2, numpy as np
import cfg
sys.path.insert(0, os.path.join(cfg.RELEASE, "experiments", "eval")); import score as S
import contrast

sp = json.load(open(cfg.SPLIT)); FOLDS4 = json.load(open(cfg.FOLDS_DET))
TEXT = os.path.join(cfg.RELEASE, "experiments", "results", "text_ocr", "text")
NAMES = ["logL", "horiz", "vert", "slant", "p_mean", "p_lo", "ink_mean", "ink_cont", "thick_rel", "border", "border_end",
         "in_sym", "on_sym_edge", "ends_on_sym", "end_sym_d0", "end_sym_d1", "in_text", "underline", "deg0", "deg1",
         "n_cross", "n_par", "page_nseg", "len_rel"]


def segd(x, y, s):
    x0, y0, x1, y1 = s[:4]; dx, dy = x1 - x0, y1 - y0; L2 = dx * dx + dy * dy
    t = 0 if L2 == 0 else max(0, min(1, ((x - x0) * dx + (y - y0) * dy) / L2)); return float(np.hypot(x - x0 - t * dx, y - y0 - t * dy))


def boxd(x, y, b):
    return float(np.hypot(max(b[0] - x, 0, x - b[2]), max(b[1] - y, 0, y - b[3])))


def samples(s, step=4):
    L = max(1.0, np.hypot(s[2] - s[0], s[3] - s[1])); t = np.linspace(0, 1, int(L // step) + 2)
    return np.stack([s[0] + (s[2] - s[0]) * t, s[1] + (s[3] - s[1]) * t], 1)


def prob_map(n, gn, k, dev="cuda:0"):
    """The U-Net map the lines came from: WORK/pipe_seg_rot4/<page>.png, or on light-line pages the U-Net on the corrected
    page (the fold model that did not see a training page, the model on all 40 pages for a test page)."""
    if k is None: return cv2.imread(f"{cfg.WORK}/pipe_seg_rot4/{n}.png", 0)
    import torch, pipe_seg as ps
    tag = "A" if n in sp["B_test"] else "-" + next(f for f, v in FOLDS4.items() if n in v)
    m = ps.UNet().to(dev); m.load_state_dict(torch.load(f"{cfg.WORK}/pipe_seg_rot4/unet_{tag}.pt", map_location=dev)); m.eval()
    return (np.clip(ps.infer(m, gn, dev), 0, 1) * 255 * (gn < 160)).astype(np.uint8)


def thickness(ink, x, y, ux, uy):
    px, py = -uy, ux; H, W = ink.shape; run = 0
    for o in range(-12, 13):
        xi, yi = int(round(x + px * o)), int(round(y + py * o))
        if 0 <= xi < W and 0 <= yi < H and ink[yi, xi]: run += 1
    return run


def page_features(n, segs, boxes, texts):
    g = cv2.imread(f"{cfg.IMG}/{n}.png", 0); gn, k = contrast.normalize(g); H, W = gn.shape; P = prob_map(n, gn, k); ink = gn < 160
    F = []; ends = [((s[0], s[1]), (s[2], s[3])) for s in segs]; Ls = [np.hypot(s[2] - s[0], s[3] - s[1]) for s in segs]; medL = float(np.median(Ls)) if Ls else 1.0
    th_all = []
    for s in segs:
        L = max(1.0, np.hypot(s[2] - s[0], s[3] - s[1])); ux, uy = (s[2] - s[0]) / L, (s[3] - s[1]) / L
        th_all.append(np.median([thickness(ink, x, y, ux, uy) for x, y in samples(s, 12)[1:-1]] or [0]))
    medT = float(np.median([t for t in th_all if t > 0] or [1]))
    for i, s in enumerate(segs):
        L = max(1.0, Ls[i]); Q = samples(s); xi = np.clip(Q[:, 0].round().astype(int), 0, W - 1); yi = np.clip(Q[:, 1].round().astype(int), 0, H - 1)
        pv = P[yi, xi].astype(float) / 255; iv = (255 - gn[yi, xi].astype(float)) / 255; ic = ink[yi, xi].mean()
        dx, dy = abs(s[2] - s[0]), abs(s[3] - s[1])
        mid = ((s[0] + s[2]) / 2, (s[1] + s[3]) / 2); bd = lambda x, y: min(x, y, W - x, H - y) / max(W, H)
        ins = np.mean([any(b[0] <= x <= b[2] and b[1] <= y <= b[3] for b in boxes) for x, y in Q[::3]]) if boxes else 0
        edge = np.mean([any(min(abs(x - b[0]), abs(x - b[2])) <= 6 and b[1] - 6 <= y <= b[3] + 6 or min(abs(y - b[1]), abs(y - b[3])) <= 6 and b[0] - 6 <= x <= b[2] + 6 for b in boxes) for x, y in Q[::3]]) if boxes else 0
        de = [min([boxd(x, y, b) for b in boxes] or [1e4]) for x, y in ends[i]]
        intext = np.mean([any(t[0] <= x <= t[2] and t[1] <= y <= t[3] for t in texts) for x, y in Q[::3]]) if texts else 0
        und = float(dy < 0.1 * dx and any(0 <= mid[1] - t[3] <= 15 and min(s[2], t[2]) - max(s[0], t[0]) > 0.5 * min(L, t[2] - t[0]) for t in texts))
        deg = [sum(1 for j, e in enumerate(ends) if j != i and min(np.hypot(p[0] - e[0][0], p[1] - e[0][1]), np.hypot(p[0] - e[1][0], p[1] - e[1][1]), segd(p[0], p[1], segs[j])) <= 12) for p in ends[i]]
        ncross = sum(1 for j, t in enumerate(segs) if j != i and segd((t[0] + t[2]) / 2, (t[1] + t[3]) / 2, s) > 12 and min(segd(x, y, s) for x, y in samples(t, 8)) <= 3)
        npar = 0
        for j, t in enumerate(segs):
            if j == i: continue
            Lt = max(1.0, Ls[j]); c = abs(((t[2] - t[0]) * (s[2] - s[0]) + (t[3] - t[1]) * (s[3] - s[1])) / (Lt * L))
            if c > 0.98 and 6 < segd((t[0] + t[2]) / 2, (t[1] + t[3]) / 2, s) <= 60 and min(Lt, L) > 0.5 * max(Lt, L): npar += 1
        F.append([np.log(L), float(dy < 0.1 * dx), float(dx < 0.1 * dy), float(dx >= 0.1 * dy and dy >= 0.1 * dx), pv.mean(), np.percentile(pv, 10),
                  iv.mean(), ic, th_all[i] / medT, bd(*mid), min(bd(*ends[i][0]), bd(*ends[i][1])), ins, edge, float(sum(d <= 12 for d in de)),
                  min(de), max(de), intext, und, min(deg), max(deg), ncross, npar, np.log(len(segs)), L / medL])
    return np.array(F, np.float32).reshape(-1, len(NAMES))


def labels(n, segs):
    R = S.Dataset(cfg.RELEASE).gt_lines(n)
    return np.array([np.mean([min([segd(x, y, r) for r in R] or [1e9]) <= 8 for x, y in samples(s, 8)]) >= 0.5 for s in segs], np.int8)


def load_boxes(path, n):
    P = json.load(open(path)); P = P.get("pages", P); v = P.get(n[7:], P.get(n, []))
    return [b[:4] if isinstance(b, list) else b["bbox"] for b in v]


def model():
    from sklearn.ensemble import HistGradientBoostingClassifier
    return HistGradientBoostingClassifier(max_iter=300, learning_rate=0.05, max_leaf_nodes=31, min_samples_leaf=20, l2_regularization=1.0, random_state=0)


if __name__ == "__main__":
    cmd = sys.argv[1]
    if cmd == "feats":
        LD, SYM, which, out = sys.argv[2:6]; D = {}
        for n in sp["A_train" if which == "train" else "B_test"]:
            segs = S.load_lines(S.find_file(LD, n, "lines.json")); segs = [list(map(float, s)) for s in segs]
            texts = [t["box"] if "box" in t else t["bbox"] for t in json.load(open(f"{TEXT}/{n}.json"))["items"]]
            texts = [[min(p[0] for p in t), min(p[1] for p in t), max(p[0] for p in t), max(p[1] for p in t)] if isinstance(t[0], (list, tuple)) else t for t in texts]
            X = page_features(n, segs, load_boxes(SYM, n), texts)
            D[n] = {"segs": segs, "X": X, "y": labels(n, segs) if which == "train" else None}
            print(n[7:50], len(segs), flush=True)
        pickle.dump(D, open(out, "wb"))
    elif cmd == "cv":
        D = pickle.load(open(sys.argv[2], "rb")); P = {}
        for f, pages in FOLDS4.items():
            tr = [n for n in D if n not in pages]
            m = model().fit(np.concatenate([D[n]["X"] for n in tr]), np.concatenate([D[n]["y"] for n in tr]))
            for n in pages: P[n] = m.predict_proba(D[n]["X"])[:, 1]
        y = np.concatenate([D[n]["y"] for n in D]); p = np.concatenate([P[n] for n in D])
        from sklearn.metrics import roc_auc_score
        print("out-of-fold AUC", round(roc_auc_score(y, p), 4), "positives", int(y.sum()), "of", len(y))
        full = model().fit(np.concatenate([D[n]["X"] for n in D]), np.concatenate([D[n]["y"] for n in D]))
        pickle.dump({"oof": P, "model": full}, open(sys.argv[3], "wb"))
    elif cmd == "apply":
        D = pickle.load(open(sys.argv[2], "rb")); M = pickle.load(open(sys.argv[3], "rb")); thr = float(sys.argv[4]); out = sys.argv[6]
        os.makedirs(out, exist_ok=True); kept = drop = 0
        for n, d in D.items():
            p = M["oof"][n] if n in M["oof"] else M["model"].predict_proba(d["X"])[:, 1] if len(d["X"]) else np.zeros(0)
            keep = [s for s, q in zip(d["segs"], p) if q >= thr]; kept += len(keep); drop += len(d["segs"]) - len(keep)
            json.dump({"solid": keep}, open(f"{out}/{n}.json", "w"))
        print("kept", kept, "dropped", drop)
