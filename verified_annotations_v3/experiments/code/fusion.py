"""Fusion of two symbol detectors: the boxes of the first plus the boxes of the second that score at least s and overlap
none of the first's (IoU < 0.3). s is chosen on the 40 training pages out of fold, both detectors on the 4 detector folds
(detectors_4folds.json), with the F1 of the other selections (selfsim.f1); the test pages take both models trained on
all 40 training pages. A detector is a results name (results/symbol_detection/{oof,test}_predictions_<name>.json, e.g.
the re-scorer exported with REL_FOLDS=det4 or a baseline's *_oofsel) or frcnn / yolo for the unselected boxes of
baselines_det.py (WORK/baselines/<kind>_F<k>.json, <kind>_40.json).
Added on 7 December 2026, after the standard detectors had been scored on the test pages; reported apart.

  python fusion.py <first> <second> <name>   -> results/symbol_detection/test_predictions_fusion_<name>.json
  e.g. python fusion.py rescorer_d4 frcnn d4_frcnn
       python fusion.py fasterrcnn_r50fpn_coco_oofsel rescorer_d4 frcnn_d4
"""
import json, os, sys
import cv2, numpy as np
import cfg
from selfsim import f1, gt_of, iou

RES = os.path.join(cfg.RELEASE, "experiments", "results", "symbol_detection")
GRID = (0.02, 0.05, 0.1, 0.2, 0.3, 0.5, 0.7, 0.8, 0.9, 0.95, 0.97, 0.98, 0.99, 0.995, 0.999, 1.01)     # 1.01: the first alone
FOLDS4 = json.load(open(cfg.FOLDS_DET)); sp = json.load(open(cfg.SPLIT))
short = lambda n: n[7:] if n.startswith("pseudo_") else n


def load(x):
    """{"oof": {page: boxes}, "test": {page: boxes}}, pages without the pseudo_ prefix."""
    if x in ("frcnn", "yolo"):
        oof = {}
        for k in FOLDS4: oof.update(json.load(open(f"{cfg.WORK}/baselines/{x}_{k}.json")))
        return {"oof": {short(n): v for n, v in oof.items()}, "test": {short(n): v for n, v in json.load(open(f"{cfg.WORK}/baselines/{x}_40.json")).items()}}
    return {s_: json.load(open(f"{RES}/{s_}_predictions_{x}.json"))["pages"] for s_ in ("oof", "test")}


def fuse(first, second, s):
    add = [d for d in second if d[4] >= s and all(iou(d[:4], o[:4]) < 0.3 for o in first)]
    return [list(o) for o in first] + [[round(float(v), 1) for v in d[:4]] + [round(float(d[4]), 4)] for d in add]


if __name__ == "__main__":
    a, b, name = sys.argv[1:4]; A, B = load(a), load(b)
    tr, te = [short(n) for n in sp["A_train"]], [short(n) for n in sp["B_test"]]
    assert all(set(X["oof"]) == set(tr) and set(X["test"]) == set(te) for X in (A, B))
    G = {short(n): gt_of(n, *cv2.imread(f"{cfg.IMG}/{n}.png", 0).shape[::-1]) for n in sp["A_train"]}
    acc = [np.mean([f1([x[:4] for x in fuse(A["oof"][n], B["oof"][n], s)], G[n]) for n in tr]) for s in GRID]
    i = int(np.argmax(acc)); s = GRID[i]
    print(" ".join(f"{g}:{v:.4f}" for g, v in zip(GRID, acc)))
    meta = {"format": "[x0, y0, x1, y1, score] in pixels of topology_verified/images/<page>.png",
            "method": f"fusion (fusion.py): the boxes of {a} plus the boxes of {b} that overlap none of them (IoU < 0.3); both from models trained on all 40 training pages",
            "selection": f"{b} boxes with score >= {s}, chosen on the 40 training pages out of fold (4 folds, F1 {acc[i]:.4f}; {a} alone {acc[-1]:.4f}); "
                         "added 7 December 2026 after the test scores of the standard detectors"}
    json.dump({**meta, "pages": {n: fuse(A["test"][n], B["test"][n], s) for n in sorted(te)}}, open(f"{RES}/test_predictions_fusion_{name}.json", "w"))
    json.dump({**meta, "pages": {n: fuse(A["oof"][n], B["oof"][n], s) for n in sorted(tr)}}, open(f"{RES}/oof_predictions_fusion_{name}.json", "w"))
    print(name, "s =", s, "training pages out of fold F1", round(acc[i], 4), f"({a} alone", round(acc[-1], 4), ")")
