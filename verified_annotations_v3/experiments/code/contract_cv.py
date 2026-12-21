"""Training-page check of a whole graph setting, out of fold: the graph classifier of graph_clean.py trained on three of
the four detector folds and applied to the fourth (dangling edges scored below 0.2 dropped), then the degree-2 junctions
merged in variants. Prints (edge F1, pair F1), macro over the 40 training pages; the line "only junctions that had
degree 2 before cleaning" is the third-version setting. Used to choose pipe U-Nets and graph-symbol selections.

  LINES_UNET=<pipe U-Net dir> JCT_MAPS=<junction U-Net dir> python contract_cv.py <training symbols json> <training lines dir>
"""
import os, sys, json, collections, numpy as np, cv2
from multiprocessing import Pool
import cfg, graph_clean as GC
sys.path.insert(0, os.path.join(cfg.RELEASE, "experiments", "eval")); import score as S


def contract(nodes, edges, keepfn):
    E = [(u, v) for u, v, *_ in edges]
    while True:
        nb = collections.defaultdict(list)
        for u, v in E: nb[u].append(v); nb[v].append(u)
        j = next((k for k in nb if k[0] == "jct" and len(nb[k]) == 2 and nb[k][0] != nb[k][1] and not keepfn(k)), None)
        if j is None: break
        a, b = nb[j]; E = [e for e in E if j not in e] + [(a, b)]
    used = {x for e in E for x in e}
    return {k: v for k, v in nodes.items() if k[0] != "jct" or k in used}, [(u, v, "solid") for u, v in E]


def scores(ds, G):
    e, p = [], []
    topo, up, bc = ds.code()
    for n, (nodes, edges, syms) in G.items():
        gn, ge, gb, gp = ds.graph(n); e.append(S.graph_score(gn, ge, gb, nodes, [(u, v) for u, v, *_ in edges], dict(syms))[2])
        p.append(S.pair_counts(S.pairs_from_edges(bc, syms, edges), S.match_iou(dict(syms), gb), gp)["F1"])
    return round(float(np.mean(e)), 4), round(float(np.mean(p)), 4)


if __name__ == "__main__":
    SYMF, LINES = sys.argv[1], sys.argv[2]
    ds = S.Dataset(cfg.RELEASE); pages = ds.pages("train")
    with Pool(12) as pl: res = pl.map(GC.build, [(n, SYMF, LINES) for n in pages])
    Gr = {n: gr for n, gr, _, _ in res}; F = {n: f for n, _, f, _ in res}; Y = {n: y for n, _, _, y in res}; P = {}
    for f, pg in GC.FOLDS4.items():
        tr = [n for n in pages if n not in pg and len(F[n][0])]
        m = GC.model().fit(np.concatenate([F[n][0] for n in tr]), np.concatenate([Y[n] for n in tr]))
        for n in pg: P[n] = m.predict_proba(F[n][0])[:, 1] if len(F[n][0]) else np.zeros(0)
    for t_ in [float(x) for x in os.environ.get("CV_THRS", "").split(",") if x]:   # CV_THRS=0.1,0.2,...: graph-classifier thresholds with the degree-2 merge
        Ct = {}
        for n, (nd, ed, sy) in Gr.items():
            bad = {k[0] for k, q in zip(F[n][1], P[n]) if q < t_}; Ct[n] = (nd, [e for i, e in enumerate(ed) if i not in bad], sy)
        od = {n: collections.Counter(x for u, v, *_ in ed for x in (u, v)) for n, (nd, ed, sy) in Gr.items()}
        print(f"threshold {t_} with the degree-2 merge", scores(ds, {n: (*contract(nd, ed, lambda k, n=n: od[n][k] != 2), sy) for n, (nd, ed, sy) in Ct.items()}), flush=True)
    thr = float(os.environ.get("CV_THR", 0.2)); C = {}
    for n, (nd, ed, sy) in Gr.items():
        bad = {k[0] for k, q in zip(F[n][1], P[n]) if q < thr}; C[n] = (nd, [e for i, e in enumerate(ed) if i not in bad], sy)
    print("no contraction (cleaned out of fold)", scores(ds, C), flush=True)
    orig = {}
    for n, (nd, ed, sy) in Gr.items():
        d = collections.Counter()
        for u, v, *_ in ed: d[u] += 1; d[v] += 1
        orig[n] = d
    J = {n: cv2.imread(f"{cfg.WORK}/pipe_seg_jct/{n}_jct.png") for n in Gr}
    def br(n, k):
        x, y = Gr[n][0][k]; xi, yi = int(round(x)), int(round(y)); w = J[n][max(0, yi - 6):yi + 7, max(0, xi - 6):xi + 7, 1]; return w.max() / 255 if w.size else 0
    for name, keep in (("contract every degree-2 junction", lambda n, k: False),
                       ("only junctions that had degree 2 before cleaning", lambda n, k: orig[n][k] != 2),
                       ("only those with branch map < 0.5", lambda n, k: br(n, k) >= 0.5),
                       ("only those with branch map < 0.3", lambda n, k: br(n, k) >= 0.3)):
        K = {n: (*contract(nd, ed, lambda k, n=n: keep(n, k)), sy) for n, (nd, ed, sy) in C.items()}
        print(name, scores(ds, K), flush=True)
