"""Re-scorer data with an eighth candidate view: the Faster R-CNN baseline of baselines_det.py.

Same as rel_data_pipe (rel_prep.py + rel_prep_pipe.py), with the Faster R-CNN boxes merged into the candidate pool:
the training pages from the fold model that did not see them (baselines_det.py, detectors_4folds.json), the test pages
from the model trained on all 40 training pages. Pipe segments, text, human boxes and their targets are built as before.
Added on 7 December 2026, after the standard detectors had been scored on the test pages; reported apart.

  python rel_prep_fr.py          -> WORK/rel_data_fr/<page>.npz   (train with REL_DATA=rel_data_fr REL_NVIEW=8)
"""
import glob, json, os, sys
import cfg
import cv2, numpy as np
from multiprocessing import Pool
HERE = os.path.dirname(os.path.abspath(__file__)); sys.path.insert(0, HERE)
from selfsim import SRC, CACHE, sp
import rescore_pool as rp
from rescore_pool import build_pool
from crop_cnn import crop
from rel_prep import one2one
OUT = f"{cfg.WORK}/rel_data_fr"; os.makedirs(OUT, exist_ok=True)
EXTRA = ["big4", "tile4", "frcnn"]
D = json.load(open(f"{CACHE}/soup5.json")); T = json.load(open(f"{CACHE}/soup5_tta.json")); X = {v: json.load(open(f"{CACHE}/{v}.json")) for v in EXTRA[:2]}
F = {}
for k in range(4): F.update(json.load(open(f"{cfg.WORK}/baselines/frcnn_F{k}.json")))
F.update(json.load(open(f"{cfg.WORK}/baselines/frcnn_40.json")))


def work(n):
    g = cv2.imread(glob.glob(f"{SRC}/{glob.escape(n)}.*")[0], 0)
    B, V = build_pool({"base": D[n], **T[n], "big4": X["big4"][n], "tile4": X["tile4"][n], "frcnn": F[n]})
    z = np.load(f"{cfg.WORK}/rel_data_pipe/{n}.npz"); G = z["G"]
    crops = np.array([(crop(g, b)[0] * 255).astype(np.uint8) for b in B]) if len(B) else np.zeros((0, 64, 64), np.uint8)
    y, tgt, has = one2one(B, G)
    np.savez_compressed(f"{OUT}/{n}.npz", B=np.asarray(B, float).reshape(-1, 4), V=V, crops=crops, y=y, tgt=tgt, has=has,
                        L=z["L"], ly=z["ly"], TX=z["TX"], G=G, WH=z["WH"])
    return len(B), int(y.sum()), len(G)


if __name__ == "__main__":
    rp.VIEWS[:] = ["base", "s1.25", "s0.8", "flipx", "flipy"] + EXTRA      # importing rel_prep already added big4 and tile4
    assert set(F) >= set(sp["A_train"] + sp["B_test"]), "Faster R-CNN predictions missing for some pages"
    with Pool(20) as p: res = np.array(p.map(work, sp["A_train"] + sp["B_test"]))
    print("candidates / positives / human boxes:", res.sum(0))
