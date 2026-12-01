"""Result files of the label-free two-stage detector (rel_prep_nolabel.py data, re-scorer tag v3_nolabel):

  results/symbol_detection/test_predictions_nolabel.json   the 25 test pages, mean of the 5 fold models
  results/symbol_detection/oof_predictions_nolabel.json    the 40 training pages, each from the fold model that did not see it

No human label is used anywhere, so the selection cannot be chosen on labels either: it is fixed in advance at
probability >= 0.5 and overlap suppression at IoU >= 0.5 (the rule of the base-detector baseline, score >= 0.50 and
NMS 0.5). For reference only, --tuned also writes *_nolabel_tuned.json with the selection chosen on the human labels of
the training pages (as for the supervised re-scorer); that variant uses 3 numbers chosen with labels.

  python export_nolabel.py [--tuned]     (environment of rel_model2.py, REL_DATA=rel_data_nolabel)
"""
import json, os, sys
import numpy as np
import cfg
import rel_model2 as M
from rescore_pool import select, nms

TAG = "v3_nolabel"; FIXED = (0.5, 0.5, 1.01)
RES = os.path.join(cfg.RELEASE, "experiments", "results", "symbol_detection"); F5 = json.load(open(cfg.FOLDS_RESCORER))
short = lambda n: n[7:] if n.startswith("pseudo_") else n


def selected(boxes, probs, t, nt, ct):           # as export_detection.py
    idx = np.where(probs >= t)[0]; k = nms([boxes[i] for i in idx], probs[idx], nt, ct)
    keep = sorted((idx[i] for i in k), key=lambda i: -probs[i])
    return [[round(float(v), 1) for v in boxes[i]] + [round(float(probs[i]), 4)] for i in keep]


oof, test = {}, {}
for k in range(5):
    for n, (p, b) in np.load(f"{M.OUTD}/{TAG}_fold{k}.npy", allow_pickle=True).item().items():
        if n in M.sp["B_test"]: test.setdefault(n, []).append((p, b))
        else: assert n in F5[sorted(F5)[k]]; oof[n] = (p, b)
assert len(oof) == 40 and len(test) == 25
test = {n: (np.mean([v[0] for v in L], 0), np.mean([v[1] for v in L], 0)) for n, L in test.items()}
sels = [("", FIXED, "fixed in advance (no label used)")]
if "--tuned" in sys.argv:
    G = {n: list(np.load(f"{cfg.WORK}/rel_data_pipe/{n}.npz")["G"]) for n in oof}      # human boxes of the training pages
    grid = [(t, nt, ct) for t in (0.1, 0.15, 0.2, 0.25, 0.3, 0.35, 0.4, 0.5, 0.6) for nt in (0.3, 0.5, 0.7, 1.01) for ct in (0.6, 0.8, 1.01)]
    acc = [np.mean([M.f1(select(list(oof[n][1]), oof[n][0], *g), G[n]) for n in oof]) for g in grid]
    sels.append(("_tuned", grid[int(np.argmax(acc))], "chosen on the human labels of the training pages (reference only)"))
for suf, (t, nt, ct), how in sels:
    meta = {"format": "[x0, y0, x1, y1, score] in pixels of topology_verified/images/<page>.png",
            "method": "label-free two-stage detector: candidates of the 5 base-detector views, re-scorer (rel_model2.py, as the supervised one) "
                      "trained on pseudo labels (base-detector boxes with score >= 0.50) of the 40 training pages, rule-based pipe segments, "
                      "PP-OCRv5 text; no human label (rel_prep_nolabel.py)",
            "selection": f"score >= {t}, then a box is dropped if it overlaps a higher-scored kept box with IoU >= {nt} or one covers >= {ct} of the other ({how})"}
    json.dump({**meta, "models": "mean of the 5 fold models", "pages": {short(n): selected(list(b), p, t, nt, ct) for n, (p, b) in sorted(test.items())}},
              open(f"{RES}/test_predictions_nolabel{suf}.json", "w"))
    json.dump({**meta, "models": "each page by the fold model that did not see it", "pages": {short(n): selected(list(b), p, t, nt, ct) for n, (p, b) in sorted(oof.items())}},
              open(f"{RES}/oof_predictions_nolabel{suf}.json", "w"))
    print("written", suf or "(fixed)", (t, nt, ct))
