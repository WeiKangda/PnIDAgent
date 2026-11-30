"""Second version of the re-scorer results: the same re-scorer trained with several random seeds (REL_SEED; tag
<tag>_s<seed>), the probabilities and refined boxes of all of them averaged.

  results/symbol_detection/oof_predictions_rescorer_v2.json    the 40 training pages, each the mean of the fold models
                                                                (one per seed) that did not see it
  results/symbol_detection/test_predictions_rescorer_v2.json   the 25 test pages, mean of the 5 fold models of every seed
  WORK/rel_runs/<name>_eval.json                                the selection, chosen on the training pages only
  results/symbol_detection/seeds_v2.json                        F1 on the training pages (out of fold) by number of seeds

  python export_detection_v2.py <name> <tag> [<tag> ...]      e.g. v3_ens5 v3_prt2cv_se v3_prt2cv_se_s1 ... _s4
Run with the environment of rel_model2.py (REL_STAGEEMB=1 REL_CVCROP=1 REL_DATA=rel_data_pipe REL_CASC=avg_first).
"""
import json, os, sys
import numpy as np
import cfg
import rel_model2 as M
from rescore_pool import select, nms

NAME, TAGS = sys.argv[1], sys.argv[2:]
RES = os.path.join(cfg.RELEASE, "experiments", "results", "symbol_detection"); F5 = json.load(open(cfg.FOLDS_RESCORER))
oof, test = {}, {}
for tag in TAGS:
    for k in range(5):
        for n, (p, b) in np.load(f"{M.OUTD}/{tag}_fold{k}.npy", allow_pickle=True).item().items():
            if n in M.sp["B_test"]: test.setdefault(n, []).append((p, b))
            else: assert n in F5[sorted(F5)[k]], (n, k); oof.setdefault(n, []).append((p, b))
assert len(oof) == 40 and len(test) == 25 and all(len(v) == len(TAGS) for v in oof.values()) and all(len(v) == 5 * len(TAGS) for v in test.values())
mean = lambda L: (np.mean([v[0] for v in L], 0), np.mean([v[1] for v in L], 0))
G = {n: list(M.V1.load(n)["G"]) for n in oof}
short = lambda n: n[7:] if n.startswith("pseudo_") else n


def selected(boxes, probs, t, nt, ct):           # as export_detection.py
    idx = np.where(probs >= t)[0]; k = nms([boxes[i] for i in idx], probs[idx], nt, ct)
    keep = sorted((idx[i] for i in k), key=lambda i: -probs[i])
    return [[round(float(v), 1) for v in boxes[i]] + [round(float(probs[i]), 4)] for i in keep]


GRID = [(t, nt, ct) for t in (0.1, 0.15, 0.2, 0.25, 0.3, 0.35, 0.4, 0.5, 0.6) for nt in (0.3, 0.5, 0.7, 1.01) for ct in (0.6, 0.8, 1.01)]


def choose(pr):
    """The selection with the best mean F1 over the training pages (as rel_model2.evaluate, without the test pages)."""
    acc = [np.mean([M.f1(select(list(pr[n][1]), pr[n][0], *g), G[n]) for n in oof]) for g in GRID]; i = int(np.argmax(acc))
    return float(acc[i]), GRID[i]


seeds = {}
for m in range(1, len(TAGS) + 1):
    a, g = choose({n: mean(L[:m]) for n, L in oof.items()}); seeds[m] = {"tags": TAGS[:m], "A_out_of_fold_F1": round(a, 4), "selection": g}
    print(m, "seeds: training pages, out of fold, F1", round(a, 4), g, flush=True)
a, (t, nt, ct) = seeds[len(TAGS)]["A_out_of_fold_F1"], seeds[len(TAGS)]["selection"]
json.dump({"A": a, "cfg": [t, nt, ct], "tags": TAGS}, open(f"{M.OUTD}/{NAME}_eval.json", "w"))
json.dump({"pages": "40 training pages, out of fold; the selection chosen on them for each number of seeds", "metric": "rel_model2.f1, mean over pages",
           "by_number_of_seeds": seeds}, open(f"{RES}/seeds_v2.json", "w"), indent=1)
meta = {"format": "[x0, y0, x1, y1, score] in pixels of topology_verified/images/<page>.png",
        "method": f"relational re-scorer as test_predictions_rescorer.json, trained with {len(TAGS)} random seeds ({', '.join(TAGS)}); probabilities and refined boxes averaged",
        "selection": f"score >= {t}, then a box is dropped if it overlaps a higher-scored kept box with IoU >= {nt} or one covers >= {ct} of the other (chosen on the training pages)"}
json.dump({**meta, "models": f"mean of the 5 fold models of each seed ({5 * len(TAGS)} models), each with its left-right flip",
           "pages": {short(n): selected(list(b), p, t, nt, ct) for n, (p, b) in sorted((n, mean(L)) for n, L in test.items())}},
          open(f"{RES}/test_predictions_rescorer_v2.json", "w"))
json.dump({**meta, "models": "each page: mean of the fold models (one per seed) that did not see it (rescorer_5folds.json)",
           "pages": {short(n): selected(list(b), p, t, nt, ct) for n, (p, b) in sorted((n, mean(L)) for n, L in oof.items())}},
          open(f"{RES}/oof_predictions_rescorer_v2.json", "w"))
print("written; selection", (t, nt, ct))
