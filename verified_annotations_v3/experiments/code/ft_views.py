"""The five base views (page, x1.25, x0.8, left-right and up-down flips) from the base detector fine-tuned on the human
boxes (task 2, finetune.py) instead of soup5: a training page from the fold model that did not see it
(detectors_4folds.json, ft_F<k>), a test page from the model fine-tuned on all 40 training pages (ft_A). Same settings
as soup5's views (selfsim.py, tta_cache.py): conf 0.05, NMS 0.5, adaptive input size.

  python ft_views.py <gpu>     -> selfsim_cache/ft5.json (page view) and ft5_tta.json (the other four)
"""
import glob, json, os, sys
import cv2
import cfg
from selfsim import SRC, CACHE, sp, adaptive
from ultralytics import YOLO

dev = int(sys.argv[1]); F4 = json.load(open(cfg.FOLDS_DET))
who = {n: f"F{k[-1]}" for k, v in F4.items() for n in v}; who.update({n: "A" for n in sp["B_test"]})
models = {k: YOLO(f"{cfg.WORK}/runs/ft_{k}/weights/last.pt") for k in ("A", "F0", "F1", "F2", "F3")}
base, tta = {}, {}
for n in sp["A_train"] + sp["B_test"]:
    m = models[who[n]]; im = cv2.imread(glob.glob(f"{SRC}/{glob.escape(n)}.*")[0]); H, W = im.shape[:2]; b = adaptive(max(W, H)); tta[n] = {}
    for tag, s, fl in (("base", 1.0, None), ("s1.25", 1.25, None), ("s0.8", 0.8, None), ("flipx", 1.0, 1), ("flipy", 1.0, 0)):
        x = cv2.flip(im, fl) if fl is not None else im
        r = m.predict(x, imgsz=b if tag == "base" else int(round(b * s / 32)) * 32, conf=0.05, iou=0.5, max_det=2000, verbose=False, device=dev)[0]
        bx = r.boxes.xyxy.cpu().numpy()
        if fl == 1: bx[:, [0, 2]] = W - bx[:, [2, 0]]
        if fl == 0: bx[:, [1, 3]] = H - bx[:, [3, 1]]
        dets = [x_.tolist() + [float(c)] for x_, c in zip(bx, r.boxes.conf.cpu().numpy())]
        if tag == "base": base[n] = dets
        else: tta[n][tag] = dets
json.dump(base, open(f"{CACHE}/ft5.json", "w")); json.dump(tta, open(f"{CACHE}/ft5_tta.json", "w")); print("FT_VIEWS_DONE", len(base))
