"""Box refinement from the tile detector: each selected box takes the coordinates of the tile-detector box (one of the
seven candidate views: 640 px native-resolution tiles, trained on the human boxes) that overlaps it most, when their IoU
is at least 0.6 (chosen on the training pages, out of fold; the tile view of a training page comes from the fold model
that did not see it). The re-scorer's refined boxes are looser (mean IoU with the reference 0.860 on the training pages,
0.900 after this step), and the graph attaches a line to a box only within 12 px.
Added on 7 December 2026, after the test pages were scored; reported apart.

  python snap_boxes.py <name> [thr]   -> results/symbol_detection/{oof,test}_predictions_<name>_snap.json
"""
import json, os, sys
import numpy as np
import cfg
from selfsim import CACHE, iou

RES = os.path.join(cfg.RELEASE, "experiments", "results", "symbol_detection")
name = sys.argv[1]; thr = float(sys.argv[2]) if len(sys.argv) > 2 else 0.6
TILE = json.load(open(f"{CACHE}/tile4.json")); key = {n[7:] if n.startswith("pseudo_") else n: n for n in TILE}
for split in ("oof", "test"):
    d = json.load(open(f"{RES}/{split}_predictions_{name}.json")); moved = 0
    for s, boxes in d["pages"].items():
        V = [v for v in TILE[key[s]] if v[4] >= 0.1]
        for b in boxes:
            if not V: break
            io = [iou(b[:4], v[:4]) for v in V]; k = int(np.argmax(io))
            if io[k] >= thr: b[:4] = [round(float(x), 1) for x in V[k][:4]]; moved += 1
    d["method"] = d.get("method", "") + f"; boxes refined by the tile detector (snap_boxes.py, IoU >= {thr})"
    json.dump(d, open(f"{RES}/{split}_predictions_{name}_snap.json", "w")); print(split, "boxes refined", moved)
