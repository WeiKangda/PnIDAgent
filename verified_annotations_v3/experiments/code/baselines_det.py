"""Standard supervised detectors as baselines for the symbol detector, trained only on the human boxes of the
training pages, as the re-scorer is:

  Faster R-CNN   torchvision fasterrcnn_resnet50_fpn_v2, COCO-pretrained
  YOLO11x        Ultralytics yolo11x.pt, COCO-pretrained (not soup5: no pseudo-labeled P&ID training)

Both are trained and run like the tile detector of the pipeline. Pages are cut at native resolution into 640 px tiles
(stride 480; tiles.py: a symbol cut to less than 60 % is painted white, every training tile also rotated by 90 degrees).
At test time they slide over the page, drop boxes on inner tile edges, and merge (NMS IoU 0.5, or 80 % covered).

Protocol:
  1. train on 35 training pages, choose the score threshold on the other 5 (A_train[::8], as the large-equipment model)
     by mean F1 at IoU 0.5;
  2. train again on all 40 training pages with the same settings, apply that threshold to the 25 test pages.
No test page is used for any choice.

  python baselines_det.py data                      # tile_base35 (train 35, val 5); tile_A (all 40) exists already
  python baselines_det.py train <frcnn|yolo> <35|40> <gpu>
  python baselines_det.py predict <frcnn|yolo> <35|40> <gpu>   # 35: the 5 validation pages; 40: the test pages
  python baselines_det.py export <frcnn|yolo>       # threshold on the validation pages -> results/symbol_detection/test_predictions_<name>.json
  python baselines_det.py export4 <frcnn|yolo>     # selection chosen on the 4-fold out-of-fold predictions of all 40 training pages
  python baselines_det.py train <frcnn|yolo> F<k> <gpu>; predict <frcnn|yolo> F<k> <gpu>   # 4 folds (detectors_4folds.json): out-of-fold
      predictions of the training pages, for the Faster R-CNN view of the re-scorer's candidate pool (rel_prep_fr.py)
"""
import glob, json, os, random, sys
import cv2, numpy as np
import cfg
from tiles import make, VAL, sp, T, STEP, gt
from tile_predict import origins, merge, EDGE

W_ = cfg.WORK; RES = os.path.join(cfg.RELEASE, "experiments", "results", "symbol_detection")
DS = {"35": f"{W_}/datasets/tile_base35", "40": f"{W_}/datasets/tile_A", **{f"F{k}": f"{W_}/datasets/tile_F{k}" for k in range(4)}}   # F<k>: all training pages but fold k
FOLDS4 = json.load(open(cfg.FOLDS_DET))
SEED = int(os.environ.get("BASE_SEED", 0)); SUF = f"_s{SEED}" if SEED else ""    # BASE_SEED: a repeated run with another seed (names get _s<seed>)
NAME = {"frcnn": "fasterrcnn_r50fpn_coco", "yolo": "yolo11x_coco", "frcnnlight": "fasterrcnn_r50fpn_coco_light", "yololight": "yolo11x_coco_light"}   # frcnnlight: light-line pages re-predicted on the page darkened by contrast.py


# ---------------- Faster R-CNN ----------------
def frcnn_model(pretrained=True):
    import torchvision
    from torchvision.models.detection import fasterrcnn_resnet50_fpn_v2
    from torchvision.models.detection.faster_rcnn import FastRCNNPredictor
    m = fasterrcnn_resnet50_fpn_v2(weights="DEFAULT" if pretrained else None, min_size=T, max_size=T, box_detections_per_img=300)
    m.roi_heads.box_predictor = FastRCNNPredictor(m.roi_heads.box_predictor.cls_score.in_features, 2)
    return m


def frcnn_train(ds, dev, out, epochs=24, bs=8):
    import torch
    random.seed(SEED); torch.manual_seed(SEED)
    items = []
    for f in sorted(glob.glob(f"{ds}/images/train/*.png")):
        lab = f.replace("/images/", "/labels/")[:-4] + ".txt"
        b = [list(map(float, l.split()[1:5])) for l in open(lab) if l.strip()] if os.path.exists(lab) else []
        items.append((f, np.array([[(cx - w / 2) * T, (cy - h / 2) * T, (cx + w / 2) * T, (cy + h / 2) * T] for cx, cy, w, h in b], np.float32).reshape(-1, 4)))
    m = frcnn_model().to(dev); m.train()
    params = [p for p in m.parameters() if p.requires_grad]
    opt = torch.optim.SGD(params, lr=0.02 * bs / 16, momentum=0.9, weight_decay=1e-4)
    steps = epochs * (len(items) // bs); sch = torch.optim.lr_scheduler.MultiStepLR(opt, [int(steps * 2 / 3), int(steps * 11 / 12)], 0.1)
    it = 0
    for ep in range(epochs):
        random.shuffle(items); tot = 0
        for i in range(0, len(items) - bs + 1, bs):
            ims, tg = [], []
            for f, b in items[i:i + bs]:
                im = cv2.imread(f); b = b.copy()
                if random.random() < 0.5: im = im[:, ::-1]; b[:, [0, 2]] = T - b[:, [2, 0]]
                if random.random() < 0.5: im = im[::-1]; b[:, [1, 3]] = T - b[:, [3, 1]]
                ims.append(torch.tensor(np.ascontiguousarray(im[:, :, ::-1]).transpose(2, 0, 1) / 255.0, dtype=torch.float32, device=dev))
                tg.append({"boxes": torch.tensor(b, device=dev).reshape(-1, 4), "labels": torch.ones(len(b), dtype=torch.int64, device=dev)})
            if it < 500:
                for g in opt.param_groups: g["lr"] = 0.02 * bs / 16 * (it + 1) / 500      # warm-up
            loss = sum(m(ims, tg).values()); opt.zero_grad(); loss.backward(); opt.step(); sch.step(); it += 1; tot += loss.item()
        print(f"[frcnn] epoch {ep + 1}/{epochs} loss {tot / max(1, len(items) // bs):.4f}", flush=True)
    os.makedirs(out, exist_ok=True); torch.save(m.state_dict(), f"{out}/model.pt"); print("FRCNN_DONE", out, flush=True)


def frcnn_predict_page(m, path, dev):
    import torch
    im = cv2.imread(path) if isinstance(path, str) else path; H, W = im.shape[:2]; out = []; tiles = []   # a path or a BGR image
    for y0 in origins(H):
        for x0 in origins(W):
            t = im[y0:y0 + T, x0:x0 + T]
            if t.shape[0] < T or t.shape[1] < T: t = cv2.copyMakeBorder(t, 0, T - t.shape[0], 0, T - t.shape[1], cv2.BORDER_CONSTANT, value=(255, 255, 255))
            tiles.append((t, x0, y0))
    with torch.no_grad():
        for i in range(0, len(tiles), 16):
            batch = tiles[i:i + 16]
            rs = m([torch.tensor(np.ascontiguousarray(t[:, :, ::-1]).transpose(2, 0, 1) / 255.0, dtype=torch.float32, device=dev) for t, _, _ in batch])
            for r, (_, x0, y0) in zip(rs, batch):
                for b, c in zip(r["boxes"].cpu().numpy(), r["scores"].cpu().numpy()):
                    if c < 0.05: continue
                    if (b[0] < EDGE and x0 > 0) or (b[1] < EDGE and y0 > 0) or (b[2] > T - EDGE and x0 + T < W) or (b[3] > T - EDGE and y0 + T < H): continue
                    out.append([b[0] + x0, b[1] + y0, min(W, b[2] + x0), min(H, b[3] + y0), float(c)])
    return merge(out)


# ---------------- YOLO11x (COCO) ----------------
def yolo_train(ds, dev, out_name, epochs=100):
    from ultralytics import YOLO
    os.chdir(W_)
    m = YOLO("yolo11x.pt")
    m.train(data=f"{ds}/data.yaml", imgsz=T, epochs=epochs, batch=8, device=dev, patience=1000, single_cls=True, seed=SEED, deterministic=True,
            fliplr=0.5, flipud=0.5, degrees=0, hsv_h=0, hsv_s=0, hsv_v=0.2, workers=6, project=f"{W_}/runs", name=out_name, exist_ok=True, verbose=False, plots=False)
    print("YOLO_DONE", out_name, flush=True)


# ---------------- common ----------------
def pages_for(n_train): return VAL if n_train == "35" else (FOLDS4[n_train] if n_train in FOLDS4 else sp["B_test"])


def predict(kind, n_train, gpu):
    dev = f"cuda:{gpu}"; pages = pages_for(n_train); out = {}
    if kind == "frcnn":
        import torch
        m = frcnn_model(pretrained=False).to(dev); m.load_state_dict(torch.load(f"{W_}/runs/baseline_frcnn_{n_train}{SUF}/model.pt", map_location=dev)); m.eval()
        for n in pages: out[n] = frcnn_predict_page(m, f"{cfg.IMG}/{n}.png", dev)
    else:
        from ultralytics import YOLO
        from tile_predict import predict_page
        m = YOLO(f"{W_}/runs/baseline_yolo_{n_train}{SUF}/weights/last.pt")
        for n in pages: out[n] = predict_page(m, f"{cfg.IMG}/{n}.png", gpu)
    os.makedirs(f"{W_}/baselines", exist_ok=True); json.dump(out, open(f"{W_}/baselines/{kind}_{n_train}{SUF}.json", "w"))
    print("PREDICT_DONE", kind, n_train, len(out), flush=True)


def f1(pred, gtb):
    from rescore_pool import iou_mat
    if not len(pred) or not len(gtb): return 1.0 if not len(pred) and not len(gtb) else 0.0
    io = iou_mat(np.asarray(pred, float)[:, :4], np.asarray(gtb, float))[0]; used = set(); tp = 0
    for i in np.argsort(-np.asarray(pred, float)[:, 4]):
        j = int(np.argmax([io[i, k] if k not in used else -1 for k in range(io.shape[1])]))
        if io[i, j] >= 0.5 and j not in used: used.add(j); tp += 1
    return 2 * tp / (len(pred) + len(gtb))


def export(kind):
    val = json.load(open(f"{W_}/baselines/{kind}_35.json")); test = json.load(open(f"{W_}/baselines/{kind}_40.json"))
    G = {n: gt(n, *cv2.imread(f"{cfg.IMG}/{n}.png", 0).shape[::-1]) for n in val}
    grid = [round(t, 2) for t in np.arange(0.05, 0.96, 0.05)]
    acc = [np.mean([f1([b for b in val[n] if b[4] >= t], G[n]) for n in val]) for t in grid]; t = grid[int(np.argmax(acc))]
    short = lambda n: n[7:] if n.startswith("pseudo_") else n
    meta = {"format": "[x0, y0, x1, y1, score] in pixels of topology_verified/images/<page>.png",
            "method": f"{'Faster R-CNN ResNet-50 FPN v2 (torchvision)' if kind.startswith('frcnn') else 'YOLO11x (Ultralytics)'}, COCO-pretrained, trained on 640 px native-resolution tiles of the 40 training pages (baselines_det.py)",
            "selection": f"score >= {t}, chosen on the 5 validation pages A_train[::8] with the model trained on the other 35 (mean F1 there {max(acc):.3f}); tiles merged with NMS IoU 0.5 / 80 % cover"}
    json.dump({**meta, "pages": {short(n): [[round(float(v), 1) for v in b[:4]] + [round(float(b[4]), 4)] for b in test[n] if b[4] >= t] for n in sorted(test)}},
              open(f"{RES}/test_predictions_{NAME[kind]}.json", "w"))
    print(kind, "threshold", t, "validation F1", round(max(acc), 4))


GRID = [(t, nt, ct) for t in (0.02, 0.03, 0.05, 0.07, 0.1, 0.15, 0.2, 0.25, 0.3, 0.35, 0.4, 0.5, 0.6, 0.7, 0.8, 0.9) for nt in (0.3, 0.5, 0.7, 1.01) for ct in (0.6, 0.8, 1.01)]


def export4(kind):
    """The selection chosen exactly as for the re-scorer: on all 40 training pages, each predicted by the fold model that
    did not see it (4 folds), over the same grid (score threshold, overlap IoU, containment) and with the same F1
    (selfsim.f1) as export_selection_ext.py. The test pages come from the model trained on all 40 training pages."""
    from selfsim import f1 as f1s, gt_of
    from rescore_pool import select
    oof = {}
    for k in FOLDS4: oof.update(json.load(open(f"{W_}/baselines/{kind}_{k}{SUF}.json")))
    test = json.load(open(f"{W_}/baselines/{kind}_40{SUF}.json")); assert len(oof) == 40 and len(test) == 25
    G = {n: gt_of(n, *cv2.imread(f"{cfg.IMG}/{n}.png", 0).shape[::-1]) for n in oof}
    def sel(b, g):
        b = np.asarray(b, float).reshape(-1, 5); return select([list(x) for x in b[:, :4]], b[:, 4], *g)
    acc = [np.mean([f1s(sel(oof[n], g), G[n]) for n in oof]) for g in GRID]; i = int(np.argmax(acc)); g = GRID[i]
    short = lambda n: n[7:] if n.startswith("pseudo_") else n
    meta = {"format": "[x0, y0, x1, y1, score] in pixels of topology_verified/images/<page>.png",
            "method": f"{'Faster R-CNN ResNet-50 FPN v2 (torchvision)' if kind.startswith('frcnn') else 'YOLO11x (Ultralytics)'}, COCO-pretrained, trained on 640 px native-resolution tiles of the 40 training pages (baselines_det.py)",
            "selection": f"score >= {g[0]}, overlap IoU {g[1]}, containment {g[2]}: chosen on the 40 training pages out of fold (4 folds), F1 {acc[i]:.4f}, same grid and F1 as the re-scorer"}
    def pick(b):
        b = np.asarray(b, float).reshape(-1, 5); k = select([list(x) for x in b[:, :4]], b[:, 4], *g)
        return k
    out = {}
    for n in sorted(test):
        b = np.asarray(test[n], float).reshape(-1, 5); keep = sel(test[n], g)
        out[short(n)] = [[round(float(v), 1) for v in x[:4]] + [round(float(x[4]), 4)] for x in b if any(np.allclose(x[:4], k[:4]) for k in keep)] if len(keep) else []
    json.dump({**meta, "pages": out}, open(f"{RES}/test_predictions_{NAME[kind]}{SUF}_oofsel.json", "w"))
    oo = {}
    for n in sorted(oof):
        b = np.asarray(oof[n], float).reshape(-1, 5); keep = sel(oof[n], g)
        oo[short(n)] = [[round(float(v), 1) for v in x[:4]] + [round(float(x[4]), 4)] for x in b if any(np.allclose(x[:4], k[:4]) for k in keep)] if len(keep) else []
    json.dump({**meta, "pages": oo}, open(f"{RES}/oof_predictions_{NAME[kind]}{SUF}_oofsel.json", "w"))
    print(kind, "selection", g, "training pages out of fold F1", round(acc[i], 4))


if __name__ == "__main__":
    a = sys.argv[1:]
    if a[0] == "data": make("base35", [n for n in sp["A_train"] if n not in VAL], VAL)
    elif a[0] == "train":
        if a[1] == "frcnn": frcnn_train(DS[a[2]], f"cuda:{a[3]}", f"{W_}/runs/baseline_frcnn_{a[2]}{SUF}")
        else: yolo_train(DS[a[2]], int(a[3]), f"baseline_yolo_{a[2]}{SUF}")
    elif a[0] == "predict": predict(a[1], a[2], int(a[3]))
    elif a[0] == "export": export(a[1])
    elif a[0] == "export4": export4(a[1])
