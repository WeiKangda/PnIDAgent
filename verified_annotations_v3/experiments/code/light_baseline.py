"""The light-line correction (contrast.py) for a standard detector baseline: on the pages contrast.normalize selects, the
baseline is predicted again on the darkened page (a training page with the fold model that did not see it, a test page
with the model on all 40 training pages); the other pages keep their predictions. Then `baselines_det.py export4 <kind>light`
chooses the selection on the training pages out of fold as for the baseline.

  python light_baseline.py <frcnn|yolo> <gpu>     -> WORK/baselines/<kind>light_<F0..F3|40>.json
"""
import json, sys
import cv2, numpy as np
import cfg, contrast
from baselines_det import FOLDS4, SUF, W_, frcnn_model, frcnn_predict_page, pages_for

kind, gpu = sys.argv[1], int(sys.argv[2]); dev = f"cuda:{gpu}"
for k in (*FOLDS4, "40"):
    out = json.load(open(f"{W_}/baselines/{kind}_{k}{SUF}.json"))
    if kind == "yolo":
        from ultralytics import YOLO
        from tile_predict import predict_page
        m = YOLO(f"{W_}/runs/baseline_yolo_{k}{SUF}/weights/last.pt"); pred = lambda im: predict_page(m, im, gpu)
    else:
        import torch
        m = frcnn_model(pretrained=False).to(dev); m.load_state_dict(torch.load(f"{W_}/runs/baseline_frcnn_{k}{SUF}/model.pt", map_location=dev)); m.eval()
        pred = lambda im: frcnn_predict_page(m, im, dev)
    for n in pages_for(k):
        g2, s = contrast.normalize(cv2.imread(f"{cfg.IMG}/{n}.png", 0))
        if s is None: continue
        out[n] = pred(cv2.cvtColor(np.round(g2).astype(np.uint8), cv2.COLOR_GRAY2BGR)); print(k, n[7:50], len(out[n]), flush=True)
    json.dump(out, open(f"{W_}/baselines/{kind}light_{k}{SUF}.json", "w"))
print("LIGHT_DONE", kind)
