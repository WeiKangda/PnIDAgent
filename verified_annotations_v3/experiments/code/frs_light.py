"""The light-line correction (contrast.py) for the re-scorer whose base views come from Faster R-CNN (rel_data_frs): on
the pages contrast.normalize selects, the five Faster R-CNN views are predicted again on the darkened page, the pool is
rebuilt, and the crops and pipe segments are taken from the darkened page; then the re-scorer predicts again. A training
page uses the fold models (Faster R-CNN, U-Net, re-scorer) that did not see it; a test page the models on all 40
training pages. The other pages keep their predictions. Added on 7 December 2026, after the test pages were scored.

  python frs_light.py <tag> <gpu>   -> WORK/rel_runs/<tag>_light_fold<k>.npy, <tag>_light_foldfull.npy
Environment of rel_model2.py with REL_DATA=rel_data_frs REL_FOLDS=det4 (and REL_DETDIR/REL_DETDIM for a tag with det).
Single-detector ablation: REL_ONLY=1 REL_NVIEW=5 (only the five views), with VIEW_DET=yolo for the YOLO11x views.
"""
import glob, json, os, sys
import cv2, numpy as np, torch
import cfg, contrast, pipe_seg as ps, rel_model2 as M
import rescore_pool as rp
from rescore_pool import build_pool
from structure import segments
from crop_cnn import crop
from rel_prep import one2one
from selfsim import CACHE, gt_of
from baselines_det import frcnn_model, frcnn_predict_page, FOLDS4, SUF      # SUF: BASE_SEED models

tag, gpu = sys.argv[1:3]; dev = f"cuda:{gpu}"; R = M.OUTD
sp = json.load(open(cfg.SPLIT)); F4 = M.V1.folds5(); FP = json.load(open(cfg.FOLDS_PIPE))
ONLY = os.environ.get("REL_ONLY") == "1"; YOLO_ = os.environ.get("VIEW_DET") == "yolo"
EXTRA = [float(x) for x in os.environ.get("VIEW_EXTRA", "").split(",") if x]   # VIEW_EXTRA=0.5,0.33: more down-scaled views of the same model (large equipment)
rp.VIEWS[:] = ["base", "s1.25", "s0.8", "flipx", "flipy"] + [f"s{e:g}" for e in EXTRA] + ([] if ONLY else ["big4", "tile4"])
BIGA = json.load(open(f"{CACHE}/big4.json")); BIGB = json.load(open(f"{CACHE}/big_B40.json")); TILE = json.load(open(f"{CACHE}/tile4.json"))
who = {n: k for k, v in FOLDS4.items() for n in v}; who.update({n: "40" for n in sp["B_test"]})


def views(m, im):
    H, W = im.shape[:2]; out = {}
    for t, s, fl in (("base", 1.0, None), ("s1.25", 1.25, None), ("s0.8", 0.8, None), ("flipx", 1.0, 1), ("flipy", 1.0, 0), *((f"s{e:g}", e, None) for e in EXTRA)):
        x = cv2.flip(im, fl) if fl is not None else im
        if s != 1.0: x = cv2.resize(x, (round(W * s), round(H * s)), interpolation=cv2.INTER_AREA if s < 1 else cv2.INTER_LINEAR)
        if YOLO_:
            from tile_predict import predict_page
            bx = np.asarray(predict_page(m, x, int(gpu)), float).reshape(-1, 5)
        else: bx = np.asarray(frcnn_predict_page(m, x, dev), float).reshape(-1, 5)
        bx[:, :4] /= s
        if fl == 1: bx[:, [0, 2]] = W - bx[:, [2, 0]]
        if fl == 0: bx[:, [1, 3]] = H - bx[:, [3, 1]]
        out[t] = bx.tolist()
    return out


def redo(n, model):
    g = M.page_img(n); g2, k = contrast.normalize(g)
    if k is None: return None
    g2 = np.round(g2).astype(np.uint8); H, W = g.shape; train = n in sp["A_train"]
    if YOLO_:
        from ultralytics import YOLO
        fr = YOLO(f"{cfg.WORK}/runs/baseline_yolo_{who[n]}{SUF}/weights/last.pt")
    else:
        fr = frcnn_model(pretrained=False).to(dev); fr.load_state_dict(torch.load(f"{cfg.WORK}/runs/baseline_frcnn_{who[n]}{SUF}/model.pt", map_location=dev)); fr.eval()
    v = views(fr, cv2.cvtColor(g2, cv2.COLOR_GRAY2BGR))
    B, V = build_pool(v if ONLY else {**v, "big4": BIGA[n] if train else BIGB[n], "tile4": TILE[n]})
    FU = os.environ.get("FRS_UNET")      # FRS_UNET=<pipe U-Net dir in WORK> with 4-fold models unet_-F<k>.pt / unet_A.pt (its PIPE_ENC set): the pipe tokens of rel_prep_pipe2.py
    un = ps.UNet().to(dev); un.load_state_dict(torch.load(f"{cfg.WORK}/" + ((f"{FU}/unet_-{who[n]}.pt" if train else f"{FU}/unet_A.pt") if FU else (f"pipe_seg/unet_{next(f for f in FP if n not in FP[f])}.pt" if train else "pipe_seg_v1A40/unet_A.pt")), map_location=dev)); un.eval()
    prob = (np.clip(ps.infer(un, g2, dev), 0, 1) * 255 * (g2 < 160)).astype(np.uint8)
    Hs, Vs, _ = segments(g2, 3300 / max(H, W), ink=prob >= 128)
    L = np.concatenate([np.column_stack([Hs[:, 0], Hs[:, 2] - Hs[:, 3] / 2, Hs[:, 1], Hs[:, 2] + Hs[:, 3] / 2, np.zeros(len(Hs))]),
                        np.column_stack([Vs[:, 2] - Vs[:, 3] / 2, Vs[:, 0], Vs[:, 2] + Vs[:, 3] / 2, Vs[:, 1], np.ones(len(Vs))])]) if len(Hs) + len(Vs) else np.zeros((0, 5))
    z = dict(np.load(f"{M.V1.DATA}/{n}.npz")); G = z["G"]
    y, tgt, has = one2one(B, G)
    z.update(B=np.asarray(B, float).reshape(-1, 4), V=V, crops=np.array([(crop(g2, b)[0] * 255).astype(np.uint8) for b in B]) if len(B) else np.zeros((0, 64, 64), np.uint8),
             y=y, tgt=tgt, has=has, L=L, ly=np.full(len(L), -1, np.float32))
    print(n[7:50], "k", round(k, 2), "candidates", len(B), "pipe segments", len(L), flush=True)
    return M.predict(model, z, g2, dev, 2)


def load_model(path):
    fl = os.environ.get("REL_FLAGS", "").split(",")      # REL_FLAGS=noline,notext: a re-scorer trained without these tokens
    m = M.PRT2(use_det=False, nview=int(os.environ.get("REL_NVIEW", 7)), use_line="noline" not in fl, use_text="notext" not in fl).to(dev); m.load_state_dict(torch.load(path, map_location=dev)); return m


if __name__ == "__main__":
    for k, pages in enumerate(F4):
        D = np.load(f"{R}/{tag}_fold{k}.npy", allow_pickle=True).item(); model = None
        for n in pages:
            if contrast.normalize(M.page_img(n))[1] is None: continue
            model = model or load_model(f"{R}/{tag}_fold{k}.pt"); D[n] = redo(n, model)
        np.save(f"{R}/{tag}_light_fold{k}.npy", D, allow_pickle=True)
    D = np.load(f"{R}/{tag}_foldfull.npy", allow_pickle=True).item(); model = load_model(f"{R}/{tag}_foldfull.pt")
    for n in sp["B_test"]:
        r = redo(n, model)
        if r is not None: D[n] = r
    np.save(f"{R}/{tag}_light_foldfull.npy", D, allow_pickle=True); print("FRS_LIGHT_DONE")
