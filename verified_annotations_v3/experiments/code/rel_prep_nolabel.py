"""Re-scorer data without any human label (the label-free variant of the two-stage detector).

Same tokens and format as rel_prep.py, with every input or target that came from human labels replaced:
  candidates  only the 5 views of the base detector soup5 (trained without human labels of these pages); the tile and
              large-equipment views, trained on human boxes, are left out (their score columns are 0)
  pipes       rule-based horizontal / vertical segments of the ink (structure.segments), not the U-Net trained on human
              pipe lines; no pipe label for the auxiliary head (ly = -1)
  text        PP-OCRv5 readings with score >= 0.5 (no labels), as before
  targets     pseudo labels: the boxes of soup5 on the page with score >= 0.50 (the base-detector baseline), used for the
              one-to-one positives and the box targets exactly as rel_prep.py uses the human boxes
The crop encoder is pretrained without human labels (as before). Human boxes are used only to score the results.
Output: WORK/rel_data_nolabel/<page>.npz        python rel_prep_nolabel.py
"""
import glob, json, os, sys
import cfg
import cv2, numpy as np
from multiprocessing import Pool
HERE = os.path.dirname(os.path.abspath(__file__)); sys.path.insert(0, HERE)
from selfsim import SRC, CACHE, sp
import rescore_pool as rp
from rescore_pool import build_pool
from structure import segments
from crop_cnn import crop
from rel_prep import one2one
OUT = f"{cfg.WORK}/rel_data_nolabel"; os.makedirs(OUT, exist_ok=True)
PSEUDO_MIN = 0.50
D = json.load(open(f"{CACHE}/soup5.json")); T = json.load(open(f"{CACHE}/soup5_tta.json"))


def work(n):
    g = cv2.imread(glob.glob(f"{SRC}/{glob.escape(n)}.*")[0], 0); H, W = g.shape; sc = 3300 / max(H, W)
    B, V = build_pool({"base": D[n], **T[n], "big4": [], "tile4": []})
    G = np.array([d[:4] for d in D[n] if d[4] >= PSEUDO_MIN], float).reshape(-1, 4)
    crops = np.array([(crop(g, b)[0] * 255).astype(np.uint8) for b in B]) if len(B) else np.zeros((0, 64, 64), np.uint8)
    y, tgt, has = one2one(B, G)
    Hs, Vs, _ = segments(g, sc)
    L = np.concatenate([np.column_stack([Hs[:, 0], Hs[:, 2] - Hs[:, 3] / 2, Hs[:, 1], Hs[:, 2] + Hs[:, 3] / 2, np.zeros(len(Hs))]),
                        np.column_stack([Vs[:, 2] - Vs[:, 3] / 2, Vs[:, 0], Vs[:, 2] + Vs[:, 3] / 2, Vs[:, 1], np.ones(len(Vs))])]) if len(Hs) + len(Vs) else np.zeros((0, 5))
    ly = np.full(len(L), -1, np.float32)
    tx = [t["box"] + [sum(ch.isalnum() for ch in t["text"]), sum(ch.isdigit() for ch in t["text"])] for t in json.load(open(f"{cfg.OCR_RAW}/{n}.json")) if t["score"] >= 0.5]
    np.savez_compressed(f"{OUT}/{n}.npz", B=np.asarray(B, float).reshape(-1, 4), V=V, crops=crops, y=y, tgt=tgt, has=has, L=L, ly=ly,
                        TX=np.array(tx, float).reshape(-1, 6), G=G, WH=np.array([W, H]))
    return len(B), int(y.sum()), len(G), len(L), len(tx)


if __name__ == "__main__":
    if "big4" not in rp.VIEWS: rp.VIEWS.extend(["big4", "tile4"])
    with Pool(20) as p: res = np.array(p.map(work, sp["A_train"] + sp["B_test"]))
    print("candidates / positives / pseudo boxes / segments / text:", res.sum(0))
