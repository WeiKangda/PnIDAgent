"""Cache of the symbol classifier (symbol_classifier/build_cache.py) with two options: the context words from the PP-OCRv5
text of the page (results/text_ocr/text, as on new pages) instead of the reference text layer, and the crop side.
Labels from the current symbol_classes/symbol_classes.csv (with the reviewed classes).

  python classifier_cache.py OUT [ref|ocr] [SIDE]        # default ocr 192
  CLS_ARCH=convnext_tiny CLS_DETAUG=1 python train_classifier_train_pages.py --cache OUT --save WORK/classifier_tp_ocr192da_s0.pt --seed 0
"""
import json, os, sys
import numpy as np
import cfg
sys.path.insert(0, os.path.join(cfg.RELEASE, "..", "symbol_classifier"))
import common                                                                  # noqa: E402
from common import by_page, context_features, legend_crops, load_classes, load_dataset, page_image   # noqa: E402

out = sys.argv[1]; src = sys.argv[2] if len(sys.argv) > 2 else "ocr"; S = int(sys.argv[3]) if len(sys.argv) > 3 else 192
os.makedirs(out, exist_ok=True); common.crop.__defaults__ = (S, 0.08)        # crop side S for the boxes and the legend symbols
OCR = os.path.join(cfg.RELEASE, "experiments", "results", "text_ocr", "text")
rows = load_dataset(); classes, cinfo = load_classes(); crops = np.zeros((len(rows), S, S), np.uint8); ctx = None
for page, ids in by_page(rows).items():
    g = page_image(page)
    for i in ids: crops[i] = common.crop(g, rows[i]["bbox"])
    tf = f"{OCR}/{page}.json" if src == "ocr" else os.path.join(common.DATA, "text", f"{page}.json")
    c = context_features([rows[i] for i in ids], [{"box": it["box"], "text": it["text"]} for it in json.load(open(tf))["items"]], None)
    if ctx is None: ctx = np.zeros((len(rows), c.shape[1]), np.float32)
    ctx[ids] = c
acts = sorted({r["actuator"] for r in rows}); pos = ["open", "closed"]
np.savez_compressed(f"{out}/dataset.npz", crops=crops, ctx_text=ctx, ctx_topo=ctx,
                    cls=np.array([classes.index(r["class"]) for r in rows]), act=np.array([acts.index(r["actuator"]) for r in rows]),
                    pos=np.array([pos.index(r["normal_position"]) if r["normal_position"] in pos else -1 for r in rows]),
                    page=np.array([r["page"] for r in rows]), family=np.array([r["family"] for r in rows]), box_id=np.array([r["box_id"] for r in rows]),
                    review=np.array([r["review"] for r in rows]), uncertain=np.array([r["uncertain"] for r in rows]),
                    ft=np.array([r["ft_component_type"] for r in rows]))
lc, lcls, lsrc, lid = legend_crops(classes)
np.savez_compressed(f"{out}/legend.npz", crops=lc, cls=lcls, source=lsrc, legend_id=lid)
json.dump({"classes": classes, "actuators": acts, "positions": pos, "groups": {c: cinfo[c]["group"] for c in classes}}, open(f"{out}/meta.json", "w"), indent=1)
print(out, len(rows), "boxes,", len(lc), "legend symbols, crops", crops.shape[1:], "context from", src)
