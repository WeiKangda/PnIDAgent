"""The five base views (page, x1.25, x0.8, left-right and up-down flips) from the Faster R-CNN baseline of baselines_det.py
instead of soup5, for a re-scorer whose first stage is Faster R-CNN: a training page from the fold model that did not see
it (detectors_4folds.json, baseline_frcnn_F<k>), a test page from the model trained on all 40 training pages
(baseline_frcnn_40). Each view slides the 640 px tiles over the transformed page (score >= 0.05) and is mapped back.
Added on 7 December 2026, after the standard detectors had been scored on the test pages; reported apart.

  python fr_views.py <gpu>     -> selfsim_cache/fr5.json (page view) and fr5_tta.json (the other four)
  VIEW_DET=yolo python fr_views.py <gpu>   -> yv5.json, yv5_tta.json: the same five views from the YOLO11x baseline
                                              (baseline_yolo_F<k> / baseline_yolo_40), for the single-detector ablation
"""
import json, os, sys
import cv2, numpy as np, torch
import cfg
from selfsim import CACHE, sp
from baselines_det import frcnn_model, frcnn_predict_page, FOLDS4, SUF      # SUF: BASE_SEED models

dev = f"cuda:{sys.argv[1]}"
who = {n: k for k, v in FOLDS4.items() for n in v}; who.update({n: "40" for n in sp["B_test"]})
YOLO_ = os.environ.get("VIEW_DET") == "yolo"; models = {}
EXTRA = [float(x) for x in os.environ.get("VIEW_EXTRA", "").split(",") if x]   # VIEW_EXTRA=0.5,0.33: more down-scaled views of the same model (large equipment)
for k in ("40", *FOLDS4):
    if YOLO_:
        from ultralytics import YOLO
        models[k] = YOLO(f"{cfg.WORK}/runs/baseline_yolo_{k}{SUF}/weights/last.pt"); continue
    m = frcnn_model(pretrained=False).to(dev); m.load_state_dict(torch.load(f"{cfg.WORK}/runs/baseline_frcnn_{k}{SUF}/model.pt", map_location=dev)); m.eval(); models[k] = m
if YOLO_:
    from tile_predict import predict_page
    frcnn_predict_page = lambda m, x, d: predict_page(m, x, int(sys.argv[1]))
base, tta = {}, {}
for n in sp["A_train"] + sp["B_test"]:
    m = models[who[n]]; im = cv2.imread(f"{cfg.IMG}/{n}.png"); H, W = im.shape[:2]; tta[n] = {}
    for tag, s, fl in (("base", 1.0, None), ("s1.25", 1.25, None), ("s0.8", 0.8, None), ("flipx", 1.0, 1), ("flipy", 1.0, 0), *((f"s{e:g}", e, None) for e in EXTRA)):
        x = cv2.flip(im, fl) if fl is not None else im
        if s != 1.0: x = cv2.resize(x, (round(W * s), round(H * s)), interpolation=cv2.INTER_AREA if s < 1 else cv2.INTER_LINEAR)
        bx = np.asarray(frcnn_predict_page(m, x, dev), float).reshape(-1, 5)
        bx[:, :4] /= s
        if fl == 1: bx[:, [0, 2]] = W - bx[:, [2, 0]]
        if fl == 0: bx[:, [1, 3]] = H - bx[:, [3, 1]]
        dets = [[round(float(v), 2) for v in b] for b in bx]
        if tag == "base": base[n] = dets
        else: tta[n][tag] = dets
    print(n[7:50], who[n], len(base[n]), flush=True)
V5 = (f"yv{5 + len(EXTRA)}" if YOLO_ else "fr5")
json.dump(base, open(f"{CACHE}/{V5}{SUF}.json", "w")); json.dump(tta, open(f"{CACHE}/{V5}{SUF}_tta.json", "w")); print("FR_VIEWS_DONE", V5, len(base))
