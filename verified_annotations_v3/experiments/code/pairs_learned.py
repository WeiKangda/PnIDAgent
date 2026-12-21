"""Connected symbol pairs from a learned model, without the rule-based graph assembler (topo.build, xcross, graph_clean).

For each graph symbol, minimum-cost paths over the pipe probability map (pipe U-Net, 4x max-pooled) to the other symbols,
every other symbol box blocked, so a path never passes through a third symbol. Each candidate pair (the 6 cheapest
targets of either symbol) gets measurements along its path: cost, length, gap pixels (pipe probability < 0.3), longest
gap, turns, turns where the pipe also runs straight on (a crossing without a dot), the junction U-Net's end / branch /
symbol-contact values along the path and at its ends, symbol scores and sizes, the cost ranks. A gradient-boosting
classifier decides which pairs are connected. It is trained on the training pages out of fold (the 4 detector folds),
its threshold chosen there on the pair F1; the test pages use the model trained on all 40 training pages.
Added on 20 December 2026 as the learned alternative to step 9 (only symbol pairs, no junctions, so no edge F1).

  python pairs_learned.py feats <graph symbols oof json> <graph symbols test json> <out dir>
  python pairs_learned.py fit <out dir>        -> out dir/oof.json, test.json ({"pages": {page: {"connections": [...]}}}),
                                                  scored with ../eval/score.py pairs (symbols matched by IoU)
Environment: LINES_UNET (pipe maps, default pipe_seg_cnxsT), JCT_MAPS (default pipe_seg_jctS).
"""
import json, os, sys
from multiprocessing import Pool
import cv2, numpy as np
from skimage.graph import MCP_Geometric
import cfg
sys.path.insert(0, os.path.join(cfg.RELEASE, "experiments", "eval"))
import score as S

SC, K_NEAR, GAPMAX = 4, int(os.environ.get("PL_K", 6)), 60
PM = os.environ.get("LINES_UNET", "pipe_seg_cnxsT"); JM = os.environ.get("JCT_MAPS", "pipe_seg_jctS")
sp = json.load(open(cfg.SPLIT)); F4 = json.load(open(cfg.FOLDS_DET)); ds = S.Dataset(cfg.RELEASE)
NAMES = ["cost", "length", "euclid", "border", "ratio", "gap_px", "gap_run", "p_mean", "p_min", "turns", "cross_turns",
         "tee_turns", "tee_max", "tee_peaks", "end_max", "end_peaks", "con_a", "con_b", "score_a", "score_b", "size_a", "size_b",
         "rank_ab", "rank_ba", "n_cand_a", "n_cand_b"]


def pool4(a):
    H, W = a.shape[:2]; h, w = H // SC, W // SC
    return a[:h * SC, :w * SC].reshape(h, SC, w, SC, *a.shape[2:]).max(axis=(1, 3))


def ring(b, h, w, d=1):
    x0, y0, x1, y1 = [int(v) for v in (b[0] / SC - d, b[1] / SC - d, b[2] / SC + d, b[3] / SC + d)]
    x0, y0, x1, y1 = max(0, x0), max(0, y0), min(w - 1, x1), min(h - 1, y1)
    pts = [(y0, x) for x in range(x0, x1 + 1)] + [(y1, x) for x in range(x0, x1 + 1)] + [(y, x0) for y in range(y0, y1 + 1)] + [(y, x1) for y in range(y0, y1 + 1)]
    return list(dict.fromkeys(pts))


def inner(b, h, w):
    return max(0, int(b[1] / SC)), min(h, int(np.ceil(b[3] / SC)) + 1), max(0, int(b[0] / SC)), min(w, int(np.ceil(b[2] / SC)) + 1)


def path_feats(path, p, J, X4):
    P = np.array(path); n = len(P)
    pv = p[P[:, 0], P[:, 1]]; core = pv[2:-2] if n > 6 else pv
    gap = core < 0.3; run = best = 0
    for v in gap:
        run = run + 1 if v else 0; best = max(best, run)
    turns = cross = tee = 0; last = -99; h, w = p.shape
    for i in range(3, n - 3):
        u = P[i] - P[i - 3]; v = P[i + 3] - P[i]
        nu, nv = np.hypot(*u), np.hypot(*v)
        if nu == 0 or nv == 0 or i - last < 4: continue
        if np.dot(u, v) / (nu * nv) < 0.64:                      # direction changes by more than about 50 degrees
            turns += 1; last = i; q = P[i]; uu, vv = u / nu, v / nv
            at = lambda y, x: p[max(0, y - 1):y + 2, max(0, x - 1):x + 2].max()       # 1 px slack across the line
            ahead = [at(int(np.clip(round(q[0] + uu[0] * k), 0, h - 1)), int(np.clip(round(q[1] + uu[1] * k), 0, w - 1))) for k in (3, 4, 5, 6)]
            behind = [at(int(np.clip(round(q[0] - vv[0] * k), 0, h - 1)), int(np.clip(round(q[1] - vv[1] * k), 0, w - 1))) for k in (3, 4, 5, 6)]
            jt = J[max(0, q[0] - 2):q[0] + 3, max(0, q[1] - 2):q[1] + 3, 1].max()
            if jt >= 0.3: tee += 1
            elif X4[max(0, q[0] - 1):q[0] + 2, max(0, q[1] - 1):q[1] + 2].any(): cross += 1   # turn at a four-way point that is no junction
    jt, je = J[P[:, 0], P[:, 1], 1], J[P[:, 0], P[:, 1], 0]
    peaks = lambda a: int(np.sum((a[1:-1] >= 0.5) & (a[1:-1] >= a[:-2]) & (a[1:-1] > a[2:])))
    con = lambda q: J[max(0, q[0] - 2):q[0] + 3, max(0, q[1] - 2):q[1] + 3, 2].max()
    return [n * SC, float(gap.sum()) * SC, best * SC, float(pv.mean()), float(core.min()) if len(core) else 0.0, turns, cross, tee,
            float(jt.max()), peaks(jt), float(je[2:-2].max()) if n > 4 else 0.0, peaks(je[2:-2]) if n > 6 else 0, con(P[0]), con(P[-1])]


def page(args):
    n, syms = args
    p = cv2.imread(f"{cfg.WORK}/{PM}/{n}.png", 0); J = cv2.imread(f"{cfg.WORK}/{JM}/{n}_jct.png")
    p = pool4(p.astype(np.float32) / 255); J = pool4(J.astype(np.float32) / 255); h, w = p.shape
    B = [s["box"] for s in syms]; sc = [s["score"] for s in syms]; N = len(B)
    if N < 2: return n, np.zeros((0, len(NAMES)), np.float32), []
    base = 1.0 + 30.0 * (1.0 - p) ** 2
    sh = lambda dy, dx: np.roll(np.roll(p, dy, 0), dx, 1)
    arm = lambda dy, dx: np.maximum.reduce([sh(dy * k, dx * k) for k in (2, 3, 4)]) > 0.5
    X4 = arm(0, 1) & arm(0, -1) & arm(1, 0) & arm(-1, 0) & (p > 0.5)          # pipe on all four sides
    blocked = np.zeros((h, w), bool)
    for b in B:
        y0, y1, x0, x1 = inner(b, h, w); blocked[y0:y1, x0:x1] = True
    rings = [ring(b, h, w) for b in B]
    res = {}
    for a in range(N):
        cost = np.where(blocked, 1e6, base)
        st = [q for q in rings[a] if not blocked[q]]
        if not st: continue
        m = MCP_Geometric(cost); cum, _ = m.find_costs(st)
        cand = []
        for t in range(N):
            if t == a: continue
            r = [q for q in rings[t] if not blocked[q]]
            if not r: continue
            c = [cum[q] for q in r]; i = int(np.argmin(c))
            if c[i] < 1e5: cand.append((c[i], t, r[i]))
        cand.sort()
        for rank, (c, t, q) in enumerate(cand[:K_NEAR]):
            path = m.traceback(q); f = path_feats(path, p, J, X4)
            if f[1] / SC > GAPMAX: continue
            key = (min(a, t), max(a, t))
            if key not in res or c < res[key][0]: res[key] = (c, a, t, f)
            res.setdefault(("rank",) + (a, t), rank)
        res[("ncand", a)] = sum(1 for c, _, _ in cand if c < 2000)
    rows, pairs = [], []
    ctr = lambda b: ((b[0] + b[2]) / 2, (b[1] + b[3]) / 2)
    for key, v in res.items():
        if key[0] in ("rank", "ncand"): continue
        c, a, t, f = v; (ax, ay), (bx, by) = ctr(B[a]), ctr(B[t])
        gx = max(0, max(B[a][0], B[t][0]) - min(B[a][2], B[t][2])); gy = max(0, max(B[a][1], B[t][1]) - min(B[a][3], B[t][3]))
        eu = float(np.hypot(ax - bx, ay - by)); bd = float(np.hypot(gx, gy))
        size = lambda b: float(np.sqrt(max(1, (b[2] - b[0]) * (b[3] - b[1]))))
        rows.append([c, f[0], eu, bd, f[0] / max(bd, 1.0)] + f[1:] + [sc[a], sc[t], size(B[a]), size(B[t]),
                    res.get(("rank", a, t), K_NEAR), res.get(("rank", t, a), K_NEAR), res.get(("ncand", a), 0), res.get(("ncand", t), 0)])
        pairs.append(key)
    return n, np.array(rows, np.float32).reshape(-1, len(NAMES)), pairs


def labels(n, syms, pairs):
    _, _, gb, gpairs = ds.graph(n)
    m = S.match_iou({i: s["box"] for i, s in enumerate(syms)}, gb)
    return np.array([int(a in m and b in m and tuple(sorted((m[a], m[b]))) in gpairs) for a, b in pairs], np.int8), m, gpairs


def load_syms(path):
    P = S.load_symbol_preds(path)
    return {n: S.find_page(P, n) or [] for n in sp["A_train"] + sp["B_test"]}


def cmd_feats(oof, test, out):
    os.makedirs(out, exist_ok=True)
    so, st = load_syms(oof), load_syms(test)
    jobs = [(n, so[n]) for n in sp["A_train"]] + [(n, st[n]) for n in sp["B_test"]]
    with Pool(min(20, os.cpu_count())) as pool:
        for n, X, pairs in pool.imap_unordered(page, jobs):
            syms = so[n] if n in sp["A_train"] else st[n]
            y, _, _ = labels(n, syms, pairs)
            np.savez_compressed(f"{out}/{n}.npz", X=X, pairs=np.array(pairs, int).reshape(-1, 2), y=y, boxes=np.array([s["box"] for s in syms], float).reshape(-1, 4))
            print(n[7:60], len(pairs), int(y.sum()), flush=True)
    json.dump({"oof": oof, "test": test, "features": NAMES}, open(f"{out}/meta.json", "w"))


def pair_f1(pages, Z, prob, thr):
    f = []
    for n in pages:
        z = Z[n]; pr = {tuple(map(int, p)) for p, q in zip(z["pairs"], prob[n]) if q >= thr}
        _, _, gb, gpairs = ds.graph(n)
        m = S.match_iou({i: b.tolist() for i, b in enumerate(z["boxes"])}, gb)
        f.append(S.pair_counts(pr, m, gpairs)["F1"])
    return float(np.mean(f))


def model():
    from sklearn.ensemble import HistGradientBoostingClassifier
    return HistGradientBoostingClassifier(max_iter=400, learning_rate=0.05, max_leaf_nodes=31, min_samples_leaf=20, l2_regularization=1.0, random_state=0)


def cmd_fit(out):
    Z = {n: dict(np.load(f"{out}/{n}.npz")) for n in sp["A_train"] + sp["B_test"]}
    stack = lambda ps: (np.concatenate([Z[n]["X"] for n in ps]), np.concatenate([Z[n]["y"] for n in ps]))
    prob = {}
    for k, pages in F4.items():                              # out of fold on the training pages
        X, y = stack([n for n in sp["A_train"] if n not in pages]); clf = model().fit(X, y)
        for n in pages: prob[n] = clf.predict_proba(Z[n]["X"])[:, 1] if len(Z[n]["X"]) else np.zeros(0)
    grid = [round(t, 2) for t in np.arange(0.1, 0.91, 0.05)]
    f = {t: pair_f1(sp["A_train"], Z, prob, t) for t in grid}; thr = max(f, key=f.get)
    print("training pages out of fold, pair F1 by threshold:", " ".join(f"{t}:{v:.4f}" for t, v in f.items()), "chosen", thr)
    X, y = stack(sp["A_train"]); clf = model().fit(X, y)
    for n in sp["B_test"]: prob[n] = clf.predict_proba(Z[n]["X"])[:, 1] if len(Z[n]["X"]) else np.zeros(0)
    short = lambda n: n[7:] if n.startswith("pseudo_") else n
    for name, pages in (("oof", sp["A_train"]), ("test", sp["B_test"])):
        res = {short(n): {"symbols": [{"id": i, "bbox": b.tolist()} for i, b in enumerate(Z[n]["boxes"])],
                          "connections": [list(map(int, p)) for p, q in zip(Z[n]["pairs"], prob[n]) if q >= thr]} for n in pages}
        json.dump({"pages": res, "threshold": thr}, open(f"{out}/{name}.json", "w"))
    print("train oof pair F1", round(f[thr], 4), "test pair F1", round(pair_f1(sp["B_test"], Z, prob, thr), 4))


if __name__ == "__main__":
    if sys.argv[1] == "feats": cmd_feats(*sys.argv[2:5])
    elif sys.argv[1] == "fit": cmd_fit(sys.argv[2])
