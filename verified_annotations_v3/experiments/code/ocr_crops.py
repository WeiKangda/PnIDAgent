"""PP-OCRv5 recognition on the crops of the annotated text lines of the test pages (the counterpart of baseline B4).
Each crop (the annotated box, 3 px margin, not turned upright) is read at 0, 90 cw and 90 ccw degrees by the PP-OCRv5
server recognition model with its text-line orientation classifier (which turns upside-down text); the reading with the
highest score is kept, with its rotation, as in ocr5_pages.py. Run in the PaddleOCR environment:
  python ocr_crops.py [gpu:0]      -> results/llm/b4/PP-OCRv5/pred/<page>.json (format of text/<page>.json)
"""
import json, os, sys
import cv2, numpy as np
import cfg
from paddleocr import TextRecognition, TextLineOrientationClassification

dev = sys.argv[1] if len(sys.argv) > 1 else "gpu:0"
rec = TextRecognition(model_name="PP-OCRv5_server_rec", device=dev); ori = TextLineOrientationClassification(device=dev)
OUT = os.path.join(cfg.RELEASE, "experiments", "results", "llm", "b4", "PP-OCRv5", "pred"); os.makedirs(OUT, exist_ok=True)
sp = json.load(open(cfg.SPLIT))
for n in sp["B_test"]:
    g = cv2.imread(f"{cfg.IMG}/{n}.png"); items = [t for t in json.load(open(os.path.join(cfg.RELEASE, "text", f"{n}.json")))["items"] if t["text"].strip() != "###"]
    pred = []
    for t in items:
        x0, y0, x1, y1 = (int(round(v)) for v in t["box"]); c = g[max(0, y0 - 3):y1 + 3, max(0, x0 - 3):x1 + 3]
        best = None
        for rot, code in (("0", None), ("cw", cv2.ROTATE_90_CLOCKWISE), ("ccw", cv2.ROTATE_90_COUNTERCLOCKWISE)):
            im = c if code is None else cv2.rotate(c, code)          # the same passes and labels as ocr5_pages.py
            flip = int(ori.predict(im)[0]["class_ids"][0]) == 1    # the orientation model says the line is upside down
            if flip: im = cv2.rotate(im, cv2.ROTATE_180)
            r = rec.predict(im)[0]; s = float(r["rec_score"])
            true_rot = {"0": "180", "cw": "ccw", "ccw": "cw"}[rot] if flip else rot
            if best is None or s > best[0]: best = (s, r["rec_text"], true_rot)
        pred.append({"id": t["id"], "box": t["box"], "text": best[1], "rot": best[2], "score": round(best[0], 4)})
    json.dump({"items": pred}, open(f"{OUT}/{n}.json", "w"), ensure_ascii=False); print(n[7:], len(pred), flush=True)
