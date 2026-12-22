"""A second stage for the graph: a classifier that removes dangling edges, the edges that end at a junction with no other
edge. Most of them are wrong (training pages, out of fold: 941 dangling edges, 218 in the reference): a pipe line that
was extracted too short, a piece of a non-pipe line, a line broken by a gap.

Features of a dangling edge: its length and direction; whether the other end is a symbol, and its degree; whether the
ink goes on beyond the loose end (the line was cut short) 3-12 and 12-40 px; ink around the loose end (arrowheads);
distance of the loose end to the nearest text box, symbol box, other loose end and the page border; (models with 16
features) the pipe U-Net probability 3-12 and 12-40 px beyond the loose end and 3-30 px back along the edge
(WORK/$LINES_UNET/<page>.png) and the score of the symbol at the other end; (models with 20 features, a U-Net with
PIPE_JCT=1) the line-end, branch and symbol maps at the loose end and the branch map at the other end
(WORK/$JCT_MAPS/<page>_jct.png, default $LINES_UNET).
With "contract" in the model file (third version), the junctions with exactly two links before the classifier are
then merged (A - J - B -> A - B): on the training pages, out of fold, edge F1 0.701 -> 0.714; merging every junction
left with two links (also those a dropped edge leaves behind) lowers it to 0.694.
Label: the edge is in the reference graph (ends matched as in eval/score.py: symbols at IoU >= 0.5, junctions within 20 px).
Model: gradient-boosted trees, out of fold on the training pages over the 4 detector folds; the threshold is chosen on
the training pages (graph edge F1, out of fold); the test pages use the model on all 40 training pages.
Graphs are built as eval/score.py graph --xcross --light builds them. Added on 7 December 2026, after the test pages
were scored; reported apart.

  python graph_clean.py train <training symbols json> <training lines dir> <out model.pkl>
  then: python ../eval/score.py graph --symbols ... --lines ... --xcross --light --clean <model.pkl>
"""
import collections, json, os, pickle, sys
import numpy as np
from multiprocessing import Pool
import cfg, contrast
sys.path.insert(0, os.path.join(cfg.RELEASE, "experiments", "eval")); import score as S

FOLDS4 = json.load(open(cfg.FOLDS_DET)); TEXT = os.path.join(cfg.RELEASE, "experiments", "results", "text_ocr", "text")
GRID = (0.1, 0.15, 0.2, 0.25, 0.3, 0.4, 0.5)


def boxd(x, y, b):
    return float(np.hypot(max(b[0] - x, 0, x - b[2]), max(b[1] - y, 0, y - b[3])))


MAPS = os.environ.get("LINES_UNET", "pipe_seg_rot4")
TOPO_KW = {k: int(v) for k, v in (x.split("=") for x in os.environ.get("TOPO_KW", "").split(",") if x)}   # TOPO_KW="tol=14,pad=8": topo.build snapping tolerances (default 12, 8), chosen on the training pages


def feats(n, nodes, edges, syms, g, scores=None):
    """g: the page as the graph was built on (light-line corrected); scores: {symbol id: score}.
    -> (X with 16 columns, [(edge index, loose end, other end)])."""
    H, W = g.shape; ink = g < 160; SB = dict(syms); scores = scores or {}
    import cv2
    P = cv2.imread(f"{cfg.WORK}/{MAPS}/{n}.png", 0); P = P.astype(np.float32) / 255 if P is not None and P.shape == g.shape else np.zeros(g.shape, np.float32)
    J = cv2.imread(f"{cfg.WORK}/{os.environ.get('JCT_MAPS', MAPS)}/{n}_jct.png"); J = J.astype(np.float32) / 255 if J is not None and J.shape[:2] == g.shape else np.zeros(g.shape + (3,), np.float32)
    def jv(x, y, r=6):
        x, y = int(round(x)), int(round(y)); w = J[max(0, y - r):y + r + 1, max(0, x - r):x + r + 1]
        return list(w.reshape(-1, 3).max(0)) if w.size else [0.0, 0.0, 0.0]
    texts = [t["box"] for t in json.load(open(f"{TEXT}/{n}.json"))["items"]]
    deg = collections.Counter()
    for u, v, *_ in edges: deg[u] += 1; deg[v] += 1
    def pos(k):
        if k[0] == "jct": return nodes[k]
        b = SB[k[1]]; return ((b[0] + b[2]) / 2, (b[1] + b[3]) / 2)
    ends = [k for k in nodes if k[0] == "jct" and deg[k] == 1]; rows, keys = [], []
    for idx, (u, v, *_) in enumerate(edges):
        for a, b in ((u, v), (v, u)):
            if not (a[0] == "jct" and deg[a] == 1): continue
            (ax, ay), (bx, by) = pos(a), pos(b); L = float(np.hypot(ax - bx, ay - by)) or 1.0; ux, uy = (ax - bx) / L, (ay - by) / L
            def inkfrac(d0, d1):
                h = [ink[int(round(ay + uy * d)), int(round(ax + ux * d))] if 0 <= int(round(ay + uy * d)) < H and 0 <= int(round(ax + ux * d)) < W else 0 for d in range(d0, d1)]
                return float(np.mean(h)) if h else 0.0
            x0, x1, y0, y1 = max(0, int(ax) - 15), min(W, int(ax) + 16), max(0, int(ay) - 15), min(H, int(ay) + 16)
            disc = float(ink[y0:y1, x0:x1].mean()) if x1 > x0 and y1 > y0 else 0.0
            dt = min([boxd(ax, ay, t) for t in texts] or [1e4]); dsym = min([boxd(ax, ay, q) for _, q in syms] or [1e4])
            de = min([np.hypot(ax - nodes[o][0], ay - nodes[o][1]) for o in ends if o != a] or [1e4]); bd = min(ax, ay, W - ax, H - ay) / max(W, H)
            def pm(d0, d1):
                v = [P[int(round(ay + uy * d)), int(round(ax + ux * d))] for d in range(d0, d1) if 0 <= int(round(ay + uy * d)) < H and 0 <= int(round(ax + ux * d)) < W]
                return float(np.mean(v)) if v else 0.0
            rows.append([np.log(L), float(b[0] == "sym"), deg[b], inkfrac(3, 12), inkfrac(12, 40), disc, np.log1p(dt), np.log1p(dsym), np.log1p(de), bd,
                         float(abs(uy) < 0.1), float(abs(ux) < 0.1), pm(3, 12), pm(12, 40), pm(-30, -3), scores.get(b[1], 1.0) if b[0] == "sym" else 1.0]
                        + jv(ax, ay) + [jv(bx, by)[1] if b[0] == "jct" else 0.0])
            keys.append((idx, a, b))
    return np.array(rows, np.float32).reshape(-1, 20), keys


def labels(ds, n, nodes, edges, syms, keys):
    gn, ge, gb, _ = ds.graph(n)
    m = {("sym", p): ("sym", q) for p, q in S.match_iou(dict(syms), gb, 0.5).items()}; used = set(m.values())
    gj = [(k, xy) for k, xy in gn.items() if k[0] == "jct"]; pj = [(k, xy) for k, xy in nodes.items() if k[0] == "jct"]
    for d, pk, gk in sorted(((float(np.hypot(a[0] - b[0], a[1] - b[1])), pk, gk) for pk, a in pj for gk, b in gj if np.hypot(a[0] - b[0], a[1] - b[1]) <= 20), key=lambda t: t[0]):
        if pk in m or gk in used: continue
        m[pk] = gk; used.add(gk)
    G = {tuple(sorted([u, v], key=str)) for u, v in ge if u != v}
    return np.array([a in m and b in m and tuple(sorted([m[a], m[b]], key=str)) in G for _, a, b in keys], np.int8)


def rejected(n, nodes, edges, syms, g, M, scores=None):
    """Indices of the dangling edges the model scores below its threshold; M = {"model", "thr"} (a model of 12 features
    uses the first 12 columns)."""
    X, keys = feats(n, nodes, edges, syms, g, scores)
    if not len(X): return set()
    p = M["model"].predict_proba(X[:, :M["model"].n_features_in_])[:, 1]; return {idx for (idx, _, _), q in zip(keys, p) if q < M["thr"]}


def contract(nodes, edges, paths=None, only=None):
    """Merge the junctions with exactly two links into one link (A - J - B -> A - B; the reference graphs have almost no
    junction of degree 2); only: the junctions that may be merged. Returns (nodes, edges[, paths])."""
    E = [(u, v) for u, v, *_ in edges]; Pt = [list(p) for p in paths] if paths is not None else None
    while True:
        nb = collections.defaultdict(list)
        for i, (u, v) in enumerate(E): nb[u].append(i); nb[v].append(i)
        j = next((k for k, l in nb.items() if k[0] == "jct" and len(l) == 2 and (only is None or k in only)
                  and len({x for i in l for x in E[i]} - {k}) == 2), None)
        if j is None: break
        i1, i2 = nb[j]; a = E[i1][0] if E[i1][1] == j else E[i1][1]; b = E[i2][0] if E[i2][1] == j else E[i2][1]
        if Pt is not None:
            p1 = Pt[i1] if E[i1][1] == j else [list(q[2:]) + list(q[:2]) for q in Pt[i1][::-1]]
            p2 = Pt[i2] if E[i2][0] == j else [list(q[2:]) + list(q[:2]) for q in Pt[i2][::-1]]
            newp = p1 + p2
        keep = [i for i in range(len(E)) if i not in (i1, i2)]
        E = [E[i] for i in keep] + [(a, b)]
        if Pt is not None: Pt = [Pt[i] for i in keep] + [newp]
    used = {x for e in E for x in e}; nodes = {k: v for k, v in nodes.items() if k[0] != "jct" or k in used}
    ed = [(u, v, "solid") for u, v in E]
    return (nodes, ed, Pt) if paths is not None else (nodes, ed)


def degree2(edges):
    d = collections.Counter()
    for u, v, *_ in edges: d[u] += 1; d[v] += 1
    return {k for k, c in d.items() if k[0] == "jct" and c == 2}


def clean(n, nodes, edges, syms, g, M, scores=None):
    """Drop the rejected dangling edges; with M["contract"], then merge the junctions that had two links before."""
    d2 = degree2(edges); bad = rejected(n, nodes, edges, syms, g, M, scores)
    edges = [e for i, e in enumerate(edges) if i not in bad]
    return contract(nodes, edges, only=d2) if M.get("contract") else (nodes, edges)


def model():
    from sklearn.ensemble import HistGradientBoostingClassifier
    kw = dict(max_iter=200, learning_rate=0.05, max_leaf_nodes=15, min_samples_leaf=20, l2_regularization=1.0)   # GC_PARAMS="max_iter=400,...": re-chosen on the training pages
    for x in os.environ.get("GC_PARAMS", "").split(","):
        if x: k, v = x.split("="); kw[k] = float(v) if "." in v else int(v)
    return HistGradientBoostingClassifier(**kw, random_state=0)


def build(args):
    n, symf, lines = args
    ds = S.Dataset(cfg.RELEASE); topo, up, bc = ds.code(); X = S.xcross_mod(ds)
    pr = S.find_page(S.load_symbol_preds(symf), n) or []; syms = [(i, tuple(int(round(v)) for v in p["box"])) for i, p in enumerate(pr)]; sc = {i: p["score"] for i, p in enumerate(pr)}
    segs = S.load_lines(S.find_file(lines, n, "lines.json")); Sg = [(s, "solid") for s in segs]; g = contrast.normalize(ds.gray(n))[0]
    nodes, edges, *_ = topo.build(Sg, syms, g, **TOPO_KW, decisions=X.decisions(Sg, syms, g, jmap=X.jmap_of(n, g.shape), **TOPO_KW))
    F = feats(n, nodes, edges, syms, g, sc)
    return n, (nodes, edges, syms), F, labels(ds, n, nodes, edges, syms, F[1])


def edge_f1(ds, R):
    out = []
    for n, (nodes, edges, syms) in R.items():
        gn, ge, gb, _ = ds.graph(n); out.append(S.graph_score(gn, ge, gb, nodes, [(u, v) for u, v, *_ in edges], dict(syms))[2])
    return float(np.mean(out))


if __name__ == "__main__":
    if sys.argv[1] == "train":
        symf, lines, out = sys.argv[2:5]; ds = S.Dataset(cfg.RELEASE); pages = ds.pages("train")
        with Pool(12) as p: res = p.map(build, [(n, symf, lines) for n in pages])
        Gr = {n: gr for n, gr, _, _ in res}; F = {n: f for n, _, f, _ in res}; Y = {n: y for n, _, _, y in res}; P = {}
        for f, pg in FOLDS4.items():
            tr = [n for n in pages if n not in pg and len(F[n][0])]
            m = model().fit(np.concatenate([F[n][0] for n in tr]), np.concatenate([Y[n] for n in tr]))
            for n in pg: P[n] = m.predict_proba(F[n][0])[:, 1] if len(F[n][0]) else np.zeros(0)
        def dropped(thr):
            return {n: (nd, [e for i, e in enumerate(ed) if i not in {k[0] for k, q in zip(F[n][1], P[n]) if q < thr}], sy) for n, (nd, ed, sy) in Gr.items()}
        acc = [edge_f1(ds, dropped(t)) for t in GRID]; i = int(np.argmax(acc))
        full = model().fit(np.concatenate([F[n][0] for n in pages if len(F[n][0])]), np.concatenate([Y[n] for n in pages if len(F[n][0])]))
        pickle.dump({"model": full, "thr": GRID[i], "train_edge_f1": acc[i], "train_edge_f1_before": edge_f1(ds, Gr)}, open(out, "wb"))
        print("training pages out of fold: edge F1", round(edge_f1(ds, Gr), 4), "->", " ".join(f"{t}:{a:.4f}" for t, a in zip(GRID, acc)), "chosen", GRID[i])
