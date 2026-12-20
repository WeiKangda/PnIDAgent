"""Classes and actuators for a symbol prediction file of the test pages: the symbol classifier (symbol_classifier/,
weights trained on the 40 training pages only) on every predicted box, with the PP-OCRv5 text of the page.
Writes {"pages": {page: [[x0, y0, x1, y1, score, class, actuator], ...]}} for eval/score.py symbols --classes.

  python classify_preds.py <symbols json> <classifier weights> <out json>
"""
import json, os, sys
import cfg
sys.path.insert(0, os.path.join(cfg.RELEASE, "..", "symbol_classifier"))
from predict import classify

if __name__ == "__main__":
    src, weights, out = sys.argv[1:4]
    P = json.load(open(src)); pages = P.get("pages", P); R = os.path.join(cfg.RELEASE, "experiments", "results"); res = {}
    for n, boxes in pages.items():
        full = n if n.startswith("pseudo_") else "pseudo_" + n
        text = [{"box": t["box"], "text": t["text"]} for t in json.load(open(f"{R}/text_ocr/text/{full}.json"))["items"]]
        r = classify(f"{cfg.IMG}/{full}.png", [{"id": i, "bbox": b[:4]} for i, b in enumerate(boxes)], text, weights)
        by = {s["id"]: s for s in r["symbols"]}
        res[n] = [list(b[:5]) + [by[i].get("category"), by[i].get("actuator")] for i, b in enumerate(boxes)]
    json.dump({"pages": res}, open(out, "w")); print("classified", sum(len(v) for v in res.values()), "boxes on", len(res), "pages")
