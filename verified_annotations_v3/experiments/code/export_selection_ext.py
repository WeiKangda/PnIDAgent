"""The selection of the re-scorer chosen again on the training pages with a wider grid of score thresholds.

The first grid (rel_model2.evaluate) started at 0.10, and the threshold chosen on the training pages was 0.10, at its
edge. This script adds 0.02, 0.03, 0.05 and 0.07, keeps the rest of the grid, and chooses again on the training pages
(out of fold) only. This was found on 7 December 2026, while comparing with standard detectors on the test pages, so
these results are reported apart from the original ones.

  python export_selection_ext.py <name> <tag> [<tag> ...] [full=<tag>] [tmin=0.1]
      full: test pages from the model on all 40 training pages; tmin=0.1: only the first grid (thresholds from 0.10)
  e.g. python export_selection_ext.py ext v3_prt2cv_se                       -> *_predictions_rescorer_ext.json
       python export_selection_ext.py v2_ext v3_prt2cv_se v3_prt2cv_se_s1 ... -> *_predictions_rescorer_v2_ext.json
Environment of rel_model2.py (REL_STAGEEMB=1 REL_CVCROP=1 REL_DATA=... REL_CASC=avg_first; REL_NVIEW for 8 views).
"""
import json, os, sys
import numpy as np
import cfg
import rel_model2 as M
from rescore_pool import select, nms

GRID = [(t, nt, ct) for t in (0.02, 0.03, 0.05, 0.07, 0.1, 0.15, 0.2, 0.25, 0.3, 0.35, 0.4, 0.5, 0.6, 0.7, 0.8, 0.9) for nt in (0.3, 0.5, 0.7, 1.01) for ct in (0.6, 0.8, 1.01)]
RES = os.path.join(cfg.RELEASE, "experiments", "results", "symbol_detection")
short = lambda n: n[7:] if n.startswith("pseudo_") else n


def selected(boxes, probs, t, nt, ct):           # as export_detection.py
    idx = np.where(probs >= t)[0]; k = nms([boxes[i] for i in idx], probs[idx], nt, ct)
    keep = sorted((idx[i] for i in k), key=lambda i: -probs[i])
    return [[round(float(v), 1) for v in boxes[i]] + [round(float(probs[i]), 4)] for i in keep]


if __name__ == "__main__":
    args = sys.argv[1:]; full = [a.split("=", 1)[1] for a in args if a.startswith("full=")]   # full=<tag>: test pages from <tag>_foldfull.npy
    name, tags = args[0], [a for a in args[1:] if not a.startswith(("full=", "tmin="))]
    tmin = float(next((a.split("=", 1)[1] for a in args if a.startswith("tmin=")), 0)); grid = [g for g in GRID if g[0] >= tmin]
    oof, test = {}, {}
    for tag in tags:
        for k in range(len(M.V1.folds5())):
            for n, v in np.load(f"{M.OUTD}/{tag}_fold{k}.npy", allow_pickle=True).item().items():
                (test if n in M.sp["B_test"] else oof).setdefault(n, []).append(v)
    if full:
        test = {}
        for tag in full:
            for n, v in np.load(f"{M.OUTD}/{tag}_foldfull.npy", allow_pickle=True).item().items(): test.setdefault(n, []).append(v)
    mean = lambda L: (np.mean([v[0] for v in L], 0), np.mean([v[1] for v in L], 0))
    oof = {n: mean(L) for n, L in oof.items()}; test = {n: mean(L) for n, L in test.items()}
    assert len(oof) == 40 and len(test) == 25
    G = {n: list(M.V1.load(n)["G"]) for n in oof}
    acc = [np.mean([M.f1(select(list(oof[n][1]), oof[n][0], *g), G[n]) for n in oof]) for g in grid]; i = int(np.argmax(acc)); t, nt, ct = grid[i]
    json.dump({"A": float(acc[i]), "cfg": [t, nt, ct], "tags": tags}, open(f"{M.OUTD}/sel_{name}_eval.json", "w"))
    meta = {"format": "[x0, y0, x1, y1, score] in pixels of topology_verified/images/<page>.png",
            "method": f"relational re-scorer ({', '.join(tags)}; probabilities and refined boxes averaged over the models)",
            "selection": f"score >= {t}, then a box is dropped if it overlaps a higher-scored kept box with IoU >= {nt} or one covers >= {ct} of the other "
                         f"(chosen on the training pages, out of fold, F1 {acc[i]:.4f}, on {'the first grid (thresholds from 0.10)' if tmin else 'the wider grid of export_selection_ext.py'})"}
    json.dump({**meta, "pages": {short(n): selected(list(b), p, t, nt, ct) for n, (p, b) in sorted(test.items())}}, open(f"{RES}/test_predictions_rescorer_{name}.json", "w"))
    json.dump({**meta, "pages": {short(n): selected(list(b), p, t, nt, ct) for n, (p, b) in sorted(oof.items())}}, open(f"{RES}/oof_predictions_rescorer_{name}.json", "w"))
    print(name, "selection", (t, nt, ct), "training pages out of fold F1", round(acc[i], 4))
