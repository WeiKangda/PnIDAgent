"""Pipe tokens of the re-scorer data from another pipe U-Net: the segments of its probability map (>= 0.5; training pages
from the fold model that did not see them, test pages from the model on all 40 training pages, as pipe_seg.py predict
writes them) replace L and the pipe labels ly (training pages); the other tokens stay. Added 18 December 2026.

  python rel_prep_pipe2.py <in data dir> <pipe U-Net dir> <out data dir>      (dirs in WORK)
  e.g. python rel_prep_pipe2.py rel_data_frs pipe_seg_cnxtT rel_data_frs_cx
"""
import glob, os, sys
import cfg
import cv2, numpy as np
from multiprocessing import Pool
from selfsim import SRC, sp
from structure import segments
IN, MAPS, OUT = (f"{cfg.WORK}/{a}" for a in sys.argv[1:4]); os.makedirs(OUT, exist_ok=True)


def work(n):
    z = dict(np.load(f"{IN}/{n}.npz")); g = cv2.imread(glob.glob(f"{SRC}/{glob.escape(n)}.*")[0], 0); sc = 3300 / max(g.shape)
    pm = cv2.imread(f"{MAPS}/{n}.png", 0) >= 128
    Hs, Vs, _ = segments(g, sc, ink=pm)
    L = np.concatenate([np.column_stack([Hs[:, 0], Hs[:, 2] - Hs[:, 3] / 2, Hs[:, 1], Hs[:, 2] + Hs[:, 3] / 2, np.zeros(len(Hs))]),
                        np.column_stack([Vs[:, 2] - Vs[:, 3] / 2, Vs[:, 0], Vs[:, 2] + Vs[:, 3] / 2, Vs[:, 1], np.ones(len(Vs))])]) if len(Hs) + len(Vs) else np.zeros((0, 5))
    ly = np.full(len(L), -1, np.float32)
    if n in sp["A_train"]:
        mg = np.zeros_like(g, np.uint8)
        for x0, y0, x1, y1 in cfg.lines(n): cv2.line(mg, (int(x0), int(y0)), (int(x1), int(y1)), 1, max(5, int(8 / sc)))
        ly = np.array([mg[int(max(0, (b + d) / 2 - 1)):int((b + d) / 2 + 2), int(a):int(c) + 1].mean() if t == 0 else
                       mg[int(b):int(d) + 1, int(max(0, (a + c) / 2 - 1)):int((a + c) / 2 + 2)].mean() for a, b, c, d, t in L], np.float32)
        ly = (ly >= 0.5).astype(np.float32)
    z["L"], z["ly"] = L, ly; np.savez_compressed(f"{OUT}/{n}.npz", **z)
    return len(L), int((ly == 1).sum())


if __name__ == "__main__":
    with Pool(16) as p: r = np.array(p.map(work, sp["A_train"] + sp["B_test"]))
    print("segments", r[:, 0].sum(), "on human pipes (training pages)", r[:, 1].sum())
