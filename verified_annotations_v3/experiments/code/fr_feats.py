"""Faster R-CNN appearance features of every candidate of a re-scorer data folder, for the second stage (rel_model.py
REL_DETDIR / REL_DETDIM=1024, flag det): the 1024-d output of the box head (RoIAlign on the FPN features of the 640 px
native-resolution tile, then the two fully connected layers) at the candidate box. A training page uses the fold model
that did not see it (detectors_4folds.json, baseline_frcnn_F<k>), a test page the model on all 40 training pages.
A box is pooled from the tile of the page grid that contains it with the widest margin; a box that fits no tile
(longer side above about 480 px) from its own window, scaled to 640 px.
Added on 7 December 2026, after the standard detectors had been scored on the test pages; reported apart.

  python fr_feats.py <gpu> [data folder, default rel_data_frs]   -> WORK/<data folder>_det/<page>.npy (float16, N x 1024)
"""
import json, os, sys
import cv2, numpy as np, torch
import cfg
from selfsim import sp
from tiles import T
from tile_predict import origins
from baselines_det import frcnn_model, FOLDS4

dev = f"cuda:{sys.argv[1]}"; DATA = sys.argv[2] if len(sys.argv) > 2 else "rel_data_frs"
OUT = f"{cfg.WORK}/{DATA}_det"; os.makedirs(OUT, exist_ok=True)
who = {n: k for k, v in FOLDS4.items() for n in v}; who.update({n: "40" for n in sp["B_test"]})
models = {}
for k in ("40", *FOLDS4):
    m = frcnn_model(pretrained=False).to(dev); m.load_state_dict(torch.load(f"{cfg.WORK}/runs/baseline_frcnn_{k}/model.pt", map_location=dev)); m.eval(); models[k] = m


@torch.no_grad()
def pooled(m, imgs, boxes):
    """imgs: list of 640 x 640 BGR images; boxes: list of (k, 4) arrays in their pixels -> (sum k, 1024)."""
    x = [torch.tensor(np.ascontiguousarray(t[:, :, ::-1]).transpose(2, 0, 1) / 255.0, dtype=torch.float32, device=dev) for t in imgs]
    il, _ = m.transform(x); f = m.backbone(il.tensors)
    r = [torch.tensor(b, dtype=torch.float32, device=dev) * (il.image_sizes[i][0] / T) for i, b in enumerate(boxes)]
    return m.roi_heads.box_head(m.roi_heads.box_roi_pool(f, r, il.image_sizes)).float().cpu().numpy()


def pad(t):
    return cv2.copyMakeBorder(t, 0, T - t.shape[0], 0, T - t.shape[1], cv2.BORDER_CONSTANT, value=(255, 255, 255)) if t.shape[:2] != (T, T) else t


for n in sp["A_train"] + sp["B_test"]:
    m = models[who[n]]; im = cv2.imread(f"{cfg.IMG}/{n}.png"); H, W = im.shape[:2]
    B = np.load(f"{cfg.WORK}/{DATA}/{n}.npz")["B"]; feats = np.zeros((len(B), 1024), np.float32)
    grid = [(x0, y0) for y0 in origins(H) for x0 in origins(W)]; jobs = {}; single = []
    for i, b in enumerate(B):
        best, arg = -1, None
        for x0, y0 in grid:
            mg = min(b[0] - x0, b[1] - y0, x0 + T - b[2], y0 + T - b[3])
            if mg > best: best, arg = mg, (x0, y0)
        if best >= 0: jobs.setdefault(arg, []).append(i)
        else: single.append(i)
    keys = list(jobs)
    for s in range(0, len(keys), 8):
        ks = keys[s:s + 8]
        f = pooled(m, [pad(im[y0:y0 + T, x0:x0 + T]) for x0, y0 in ks], [B[jobs[k]] - [k[0], k[1], k[0], k[1]] for k in ks])
        feats[[i for k in ks for i in jobs[k]]] = f
    for i in single:
        b = B[i]; L = 1.2 * max(b[2] - b[0], b[3] - b[1]) + 16; cx, cy = (b[0] + b[2]) / 2, (b[1] + b[3]) / 2; k = T / L
        M = np.float32([[k, 0, -(cx - L / 2) * k], [0, k, -(cy - L / 2) * k]])
        win = cv2.warpAffine(im, M, (T, T), flags=cv2.INTER_AREA, borderValue=(255, 255, 255))
        feats[i] = pooled(m, [win], [((b - [cx - L / 2, cy - L / 2, cx - L / 2, cy - L / 2]) * k)[None]])[0]
    np.save(f"{OUT}/{n}.npy", feats.astype(np.float16)); print(n[7:50], who[n], len(B), "single", len(single), flush=True)
print("FR_FEATS_DONE")
