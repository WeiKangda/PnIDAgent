"""Write the task-1 result files of the re-scorer from the fold outputs of rel_model2.py:

  results/symbol_detection/test_predictions_rescorer.json   the 25 test pages: mean of the 5 fold models
  results/symbol_detection/oof_predictions_rescorer.json    the 40 training pages, each from the fold model that did not see it
  results/symbol_detection/candidates/<page>.json            the merged candidate pool of every page with its 7 view scores
  results/symbol_detection/coverage.json                     share of reference boxes that a candidate matches at IoU >= 0.5

The selection (score threshold, overlap and containment suppression) is the one chosen on the training pages by
`rel_model2.py eval <tag>` (WORK/rel_runs/<tag>_eval.json).

  python export_detection.py <tag> [data=rel_data_pipe]
"""
import json, os, sys
import numpy as np
import cfg
from rescore_pool import nms, iou_mat

TAG = sys.argv[1]; DATA = ([a.split("=", 1)[1] for a in sys.argv[2:] if a.startswith("data=")] or ["rel_data_pipe"])[0]
OUTD = f"{cfg.WORK}/rel_runs"; RES = os.path.join(cfg.RELEASE, "experiments", "results", "symbol_detection")
os.makedirs(f"{RES}/candidates", exist_ok=True)
sp = json.load(open(cfg.SPLIT)); F5 = json.load(open(cfg.FOLDS_RESCORER))
VIEWS = ["base", "base_scale1.25", "base_scale0.8", "base_flip_lr", "base_flip_ud", "large_equipment", "tile"]
short = lambda n: n[7:] if n.startswith("pseudo_") else n


def selected(boxes, probs, t, nt, ct):
    idx = np.where(probs >= t)[0]; k = nms([boxes[i] for i in idx], probs[idx], nt, ct)
    keep = sorted((idx[i] for i in k), key=lambda i: -probs[i])
    return [[round(float(v), 1) for v in boxes[i]] + [round(float(probs[i]), 4)] for i in keep]


t, nt, ct = json.load(open(f"{OUTD}/{TAG}_eval.json"))["cfg"]
oof, test = {}, {}
for k in range(5):
    for n, (p, b) in np.load(f"{OUTD}/{TAG}_fold{k}.npy", allow_pickle=True).item().items():
        if n in sp["B_test"]: test.setdefault(n, []).append((p, b))
        else:
            assert n in F5[sorted(F5)[k]], (n, k); oof[n] = (p, b)          # a training page comes only from the model that did not see it
assert len(oof) == 40 and len(test) == 25 and all(len(v) == 5 for v in test.values())
test = {n: (np.mean([v[0] for v in L], 0), np.mean([v[1] for v in L], 0)) for n, L in test.items()}
meta = {"format": "[x0, y0, x1, y1, score] in pixels of topology_verified/images/<page>.png", "method": "relational re-scorer (rel_model2.py, two-pass cascade, crop encoder pretrained without labels, learned pipe context, PP-OCRv5 text)",
        "selection": f"score >= {t}, then a box is dropped if it overlaps a higher-scored kept box with IoU >= {nt} or one covers >= {ct} of the other (chosen on the training pages)"}
json.dump({**meta, "models": "mean of the 5 fold models, each with its left-right flip", "pages": {short(n): selected(list(b), p, t, nt, ct) for n, (p, b) in sorted(test.items())}},
          open(f"{RES}/test_predictions_rescorer.json", "w"))
json.dump({**meta, "models": "each page by the fold model that did not see it (rescorer_5folds.json), with its left-right flip", "pages": {short(n): selected(list(b), p, t, nt, ct) for n, (p, b) in sorted(oof.items())}},
          open(f"{RES}/oof_predictions_rescorer.json", "w"))
cov = {"base": [], "all_views": []}; cov_tot = {"base": [0, 0], "all_views": [0, 0]}
for n in sp["A_train"] + sp["B_test"]:
    z = np.load(f"{cfg.WORK}/{DATA}/{n}.npz"); B, V, G = z["B"], z["V"], z["G"]
    json.dump({"views": VIEWS, "boxes": [[round(float(v), 1) for v in b] + [round(float(s), 4) for s in v] for b, v in zip(B, V)]}, open(f"{RES}/candidates/{short(n)}.json", "w"))
    if n in sp["B_test"] and len(G):
        for key, m in (("base", V[:, 0] > 0), ("all_views", np.ones(len(B), bool))):
            hit = (iou_mat(G, B[m])[0].max(1) >= 0.5).sum() if m.any() else 0
            cov[key].append(hit / len(G)); cov_tot[key][0] += int(hit); cov_tot[key][1] += len(G)
json.dump({"pages": "25 test pages", "matching": "a reference box is covered when some candidate has IoU >= 0.5 with it",
           "macro": {k: round(float(np.mean(v)), 4) for k, v in cov.items()}, "micro": {k: round(a / b, 4) for k, (a, b) in cov_tot.items()},
           "covered_and_total": cov_tot}, open(f"{RES}/coverage.json", "w"), indent=1)
print("selection", (t, nt, ct), "| coverage", {k: round(float(np.mean(v)), 4) for k, v in cov.items()})
