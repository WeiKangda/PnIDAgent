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

ap = argparse.ArgumentParser(); ap.add_argument("--cache", required=True); ap.add_argument("--save", required=True); a = ap.parse_args()
d, meta = load_cache(a.cache); A = set(json.load(open(cfg.SPLIT))["A_train"])
pages = d["page"].astype(str); keep = np.array([p in A or "pseudo_" + p in A for p in pages])
d = {k: (v[keep] if hasattr(v, "__len__") and len(v) == len(keep) else v) for k, v in d.items()}
legend = dict(np.load(os.path.join(a.cache, "legend.npz")))
n_cls, n_act = len(meta["classes"]), len(meta["actuators"]); act_classes, pos_classes = T.head_classes(d, meta)
ink, ctx, yc, ya, yp = T.cat(T.tensors(d, meta), T.tensors(d, meta, legend))
print(f"training on {int(keep.sum())} boxes of {len(set(pages[keep]))} training pages + {len(T.tensors(d, meta, legend)[2])} legend symbols")
net = T.train(ink, ctx, yc, ya, yp, n_cls, n_act, T.EPOCHS)
torch.save({"state_dict": {k: (v.half() if v.is_floating_point() else v) for k, v in net.cpu().state_dict().items()},
            "classes": meta["classes"], "actuators": meta["actuators"], "positions": meta["positions"],
            "act_classes": [meta["classes"][c] for c in act_classes], "pos_classes": [meta["classes"][c] for c in pos_classes],
            "ft_types": ft_types(), "pra_modeled": {c: r["pra_modeled"] for c, r in load_classes()[1].items()},
            "crop": CROP, "hash_dim": HASH_DIM, "ctx_dim": CTX_DIM, "epochs": T.EPOCHS, "arch": os.environ.get("CLS_ARCH", "resnet18"),
            "trained_on": f"verified_annotations_v3 training pages only: {int(keep.sum())} boxes + legend symbols"}, a.save)
print("saved", a.save)
