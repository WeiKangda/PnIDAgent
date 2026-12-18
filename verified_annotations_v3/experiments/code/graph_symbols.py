"""Graph symbol files from the re-scorer's predictions (probabilities and refined boxes, WORK/rel_runs/<tag>_fold<k>.npy
for the training pages out of fold, <tag>_foldfull.npy for the test pages) at a selection: score >= t, duplicate removal
at overlap IoU nt, containment ct (rescore_pool.select); optionally boxes scored >= HI that the removal dropped are added
back unless they overlap a kept box at IoU >= 0.7. The third version uses t 0.02, nt 0.3, ct 0.8 (no add-back).

  python graph_symbols.py <t> <nt> <ct> <oof|test> <out json> [HI] [tag, default v3_frs0_light]
"""
import os, sys, json, numpy as np
os.environ.setdefault("REL_DATA", "rel_data_frs"); os.environ.setdefault("REL_FOLDS", "det4")
import cfg, rel_model2 as M
from rescore_pool import select
W = cfg.WORK; F4 = M.V1.folds5(); sp = json.load(open(cfg.SPLIT)); short = lambda n: n[7:] if n.startswith("pseudo_") else n


def make(t, nt, ct, which, HI=1.01, tag="v3_frs0_light"):
    out = {}
    if which == "oof":
        for k, pages in enumerate(F4):
            D = np.load(f"{W}/rel_runs/{tag}_fold{k}.npy", allow_pickle=True).item()
            for n in pages: out[short(n)] = D[n]
    else:
        D = np.load(f"{W}/rel_runs/{tag}_foldfull.npy", allow_pickle=True).item()
        for n in sp["B_test"]: out[short(n)] = D[n]
    res = {}
    for n, (s, rb) in out.items():
        rb = np.asarray(rb, float).reshape(-1, 4); s = np.asarray(s, float); keep = select([list(b) for b in rb], s, t, nt, ct)
        if HI < 1.0:
            K = np.array(keep, float).reshape(-1, 4)
            for i in np.argsort(-s):
                if s[i] < HI: break
                b = rb[i]
                if len(K) and any(np.allclose(b, k) for k in K): continue
                if len(K):
                    ix = np.clip(np.minimum(b[2], K[:, 2]) - np.maximum(b[0], K[:, 0]), 0, None); iy = np.clip(np.minimum(b[3], K[:, 3]) - np.maximum(b[1], K[:, 1]), 0, None)
                    I = ix * iy; U = (b[2] - b[0]) * (b[3] - b[1]) + (K[:, 2] - K[:, 0]) * (K[:, 3] - K[:, 1]) - I
                    if (I / U).max() >= 0.7: continue
                keep.append(list(b)); K = np.vstack([K, b[None]]) if len(K) else b[None]
        sc = {tuple(np.round(b, 3)): float(v) for b, v in zip(rb, s)}
        res[n] = [[round(float(v), 1) for v in b] + [round(sc[tuple(np.round(b, 3))], 4)] for b in keep]
    return res


if __name__ == "__main__":
    t, nt, ct, which, out = float(sys.argv[1]), float(sys.argv[2]), float(sys.argv[3]), sys.argv[4], sys.argv[5]
    HI = float(sys.argv[6]) if len(sys.argv) > 6 else 1.01; tag = sys.argv[7] if len(sys.argv) > 7 else "v3_frs0_light"
    json.dump({"selection": f"score >= {t}, overlap IoU {nt}, containment {ct}" + (f"; boxes scored >= {HI} added back unless overlapping a kept box at IoU >= 0.7" if HI < 1 else ""),
               "pages": make(t, nt, ct, which, HI, tag)}, open(out, "w"))
