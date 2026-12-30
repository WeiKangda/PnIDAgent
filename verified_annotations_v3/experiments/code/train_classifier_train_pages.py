"""The symbol classifier (symbol_classifier/, ResNet-18 + legend symbols) trained on the boxes of the 40 training pages
only, for the node categories of the pipeline on the test pages (the released final model saw all 65 pages).

  python ../../../symbol_classifier/build_cache.py --out CACHE
  python train_classifier_train_pages.py --cache CACHE --save WORK/classifier_train_pages.pt
  CLS_ARCH=convnext_tiny python train_classifier_train_pages.py --cache CACHE --save WORK/classifier_train_pages_convnext.pt
      (ConvNeXt-Tiny backbone; chosen on the training pages, 4 folds by document: class accuracy 0.872 against 0.844
      for ResNet-18 and 0.867 for ResNet-50; added 8 December 2026, reported apart)
"""
import argparse, json, os, sys
import numpy as np, torch
import cfg
sys.path.insert(0, os.path.join(cfg.RELEASE, "..", "symbol_classifier"))
import train_cnn as T                                                        # noqa: E402
from common import CROP, CTX_DIM, HASH_DIM, ft_types, load_cache, load_classes   # noqa: E402

def detector_boxes(d, meta, train_pages):
    """CLS_DETAUG=1: the out-of-fold boxes of the symbol detector on the training pages
    (results/symbol_detection/oof_predictions_rescorer_yvsX_light.json) that match a reference box (IoU >= 0.5, by
    score), with the labels of that box; crops and context (PP-OCRv5 text) as the classifier sees them on new pages."""
    import cv2, common
    R = os.path.join(cfg.RELEASE, "experiments", "results"); S = d["crops"].shape[1]; dash = meta["actuators"].index("-")
    oof = json.load(open(f"{R}/symbol_detection/oof_predictions_rescorer_yvsX_light.json"))["pages"]
    rows = common.load_dataset(); ref = {(r["page"], r["box_id"]): r["bbox"] for r in rows}
    iou = lambda a, b: (lambda i: i / ((a[2] - a[0]) * (a[3] - a[1]) + (b[2] - b[0]) * (b[3] - b[1]) - i + 1e-9))(
        max(0, min(a[2], b[2]) - max(a[0], b[0])) * max(0, min(a[3], b[3]) - max(a[1], b[1])))
    out = {k: [] for k in ("ink", "ctx", "cls", "act", "pos")}
    for page in sorted(set(train_pages)):
        full = page if page.startswith("pseudo_") else "pseudo_" + page; bx = sorted(oof.get(full[7:], []), key=lambda b: -b[4])
        idx = np.where(d["page"] == page)[0]; used = set(); g = cv2.imread(f"{cfg.IMG}/{full}.png", cv2.IMREAD_GRAYSCALE)
        text = [{"box": t["box"], "text": t["text"]} for t in json.load(open(f"{R}/text_ocr/text/{full}.json"))["items"]]
        c = common.context_features([{"bbox": b[:4], "box_id": i} for i, b in enumerate(bx)], text)
        for i, b in enumerate(bx):
            best, bj = 0.5, None
            for j in idx:
                v = iou(b[:4], ref[(page, int(d["box_id"][j]))])
                if j not in used and v >= best: best, bj = v, j
            if bj is None: continue
            used.add(bj); out["ink"].append(common.crop(g, b[:4], side=S)); out["ctx"].append(c[i]); out["cls"].append(d["cls"][bj])
            out["act"].append(-1 if d["act"][bj] == dash else d["act"][bj]); out["pos"].append(d["pos"][bj])
    print(f"{len(out['cls'])} detector boxes added")
    return [torch.from_numpy(255 - np.stack(out["ink"])).float().div(255).unsqueeze(1), torch.from_numpy(np.stack(out["ctx"])),
            np.array(out["cls"]), np.array(out["act"]), np.array(out["pos"])]


ap = argparse.ArgumentParser(); ap.add_argument("--cache", required=True); ap.add_argument("--save", required=True); ap.add_argument("--seed", type=int, default=0)
a = ap.parse_args()
d, meta = load_cache(a.cache); A = set(json.load(open(cfg.SPLIT))["A_train"])
pages = d["page"].astype(str); keep = np.array([p in A or "pseudo_" + p in A for p in pages])
d = {k: (v[keep] if hasattr(v, "__len__") and len(v) == len(keep) else v) for k, v in d.items()}
legend = dict(np.load(os.path.join(a.cache, "legend.npz")))
n_cls, n_act = len(meta["classes"]), len(meta["actuators"]); act_classes, pos_classes = T.head_classes(d, meta)
LEGREP = int(os.environ.get("CLS_LEGREP", "1"))       # each legend symbol repeated LEGREP times
parts = [T.tensors(d, meta)] + [T.tensors(d, meta, legend)] * LEGREP
if os.environ.get("CLS_DETAUG", "0") == "1": parts.append(detector_boxes(d, meta, pages[keep]))
ink, ctx, yc, ya, yp = T.cat(*parts)
print(f"training on {int(keep.sum())} boxes of {len(set(pages[keep]))} training pages + {len(T.tensors(d, meta, legend)[2])} legend symbols")
net = T.train(ink, ctx, yc, ya, yp, n_cls, n_act, T.EPOCHS, seed=a.seed)
torch.save({"state_dict": {k: (v.half() if v.is_floating_point() else v) for k, v in net.cpu().state_dict().items()},
            "classes": meta["classes"], "actuators": meta["actuators"], "positions": meta["positions"],
            "act_classes": [meta["classes"][c] for c in act_classes], "pos_classes": [meta["classes"][c] for c in pos_classes],
            "ft_types": ft_types(), "pra_modeled": {c: r["pra_modeled"] for c, r in load_classes()[1].items()},
            "crop": int(d["crops"].shape[1]), "legend_repeat": LEGREP, "detector_boxes": os.environ.get("CLS_DETAUG", "0") == "1",
            "class_weight_power": float(os.environ.get("CLS_WPOW", "0.25")), "logit_adjustment": float(os.environ.get("CLS_LA", "0")), "hash_dim": HASH_DIM, "ctx_dim": CTX_DIM, "epochs": T.EPOCHS, "seed": a.seed, "arch": os.environ.get("CLS_ARCH", "resnet18"),
            "trained_on": f"verified_annotations_v3 training pages only: {int(keep.sum())} boxes + legend symbols"}, a.save)
print("saved", a.save)
