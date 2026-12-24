"""Page relational model v2: cascaded box refinement + on-the-fly ROI crops.
Differences from v1 (rel_model.py):
  1. Crops are no longer precomputed: the full grayscale page sits on the GPU and 64x64 crops are cut per box with ROIAlign on the fly (square, side 1.5x the box's long side + 8, same rule as crop_cnn.crop) -> boxes anywhere can be cropped.
  2. Cascade: pass 1 outputs (is it a symbol, box refinement) -> re-crop on the refined boxes, same network runs pass 2 -> final probability + further refinement.
     One-to-one labels / regression targets are recomputed from each pass's boxes (pass 2 boxes are more accurate, so the "is the box accurate" criterion is stricter).
  3. During training candidate boxes are randomly jittered (+-6%) and labels recomputed, for more robust localization.
Everything else (three token types, geometric relation attention, text/pipes, pretrained encoder, 5 folds, evaluation) is as in v1.
  python rel_model2.py fold <k> <gpu> <tag> [wpre] [stages=2] [noline] [notext]   (noline / notext: without the pipe / text tokens)
  python rel_model2.py eval <tag>"""
import glob, json, os, re, sys, time, random
import cfg
import cv2, numpy as np, torch, torch.nn as nn, torch.nn.functional as Fn
from torchvision.ops import roi_align
HERE = os.path.dirname(os.path.abspath(__file__)); sys.path.insert(0, HERE)
from selfsim import sp, f1, SRC
import rel_model as V1
from rel_prep import one2one
OUTD = V1.OUTD; JIT = float(os.environ.get("REL_JIT", 0))


def page_img(n):
    if n.startswith("real4_"): return cv2.imread(f"{HERE}/real4/{n}.png", 0)
    return cv2.imread(glob.glob(f"{SRC}/{glob.escape(n)}.*")[0], 0)


def roi_crops(img, B):
    """img: 1x1xHxW (ink 0-1), B: Nx4 -> Nx3x64x64 [ink, box mask, ink]."""
    w, h = (B[:, 2] - B[:, 0]).clamp(min=1), (B[:, 3] - B[:, 1]).clamp(min=1); L = 1.5 * torch.maximum(w, h) + 8
    cx, cy = (B[:, 0] + B[:, 2]) / 2, (B[:, 1] + B[:, 3]) / 2
    rois = torch.stack([torch.zeros_like(cx), cx - L / 2, cy - L / 2, cx + L / 2, cy + L / 2], 1)
    a = roi_align(img, rois, (64, 64), spatial_scale=1.0, sampling_ratio=0, aligned=True)[:, 0]   # 0 = adaptive sampling (about area averaging, no aliasing when shrinking large boxes)
    k = 64 / L; xs = torch.arange(64, device=B.device) + 0.5
    mx = (xs[None] - 32).abs() <= (w * k / 2)[:, None]; my = (xs[None] - 32).abs() <= (h * k / 2)[:, None]
    m = (my[:, :, None] & mx[:, None, :]).float()
    return torch.stack([a, m, a], 1)


STORED = os.environ.get("REL_STORED") == "1"     # diagnostic: pass 1 uses precomputed crops (exactly the same input as v1)
CVCROP = os.environ.get("REL_CVCROP") == "1"     # diagnostic: on-the-fly cropping uses OpenCV (exactly how the precomputed crops were made)


def cv_crops(g, B):
    from crop_cnn import crop as _crop
    from crop_cnn import S as _S
    Bn = B.detach().cpu().numpy(); a = np.array([_crop(g, b)[0] for b in Bn]) if len(Bn) else np.zeros((0, _S, _S), np.float32)
    a = torch.tensor((a * 255).astype(np.uint8).astype(np.float32) / 255, device=B.device)
    return torch.stack([a, torch.tensor(V1.make_mask(Bn, _S), device=B.device), a], 1)


STAGE_EMB = os.environ.get("REL_STAGEEMB") == "1"     # cascade: stage embedding + halved refinement in pass 2 (Cascade R-CNN style)


CLSW = float(os.environ.get("REL_CLSW", 0))   # REL_CLSW=0.5: auxiliary task, the symbol class of every candidate matched to an annotation (training pages only)


class PRT2(V1.PRT):
    def __init__(s, *a, **kw):
        super().__init__(*a, **kw)
        if STAGE_EMB: s.stage_emb = nn.Embedding(3, 256)
        if CLSW: s.cls = nn.Linear(256, 64)

    def tokens_forward(s, P, B, img, first=False, stage=0):
        P = dict(P); P["B"] = B
        if STAGE_EMB:
            P["stage"] = stage; c, r, l = s._fwd(P, B, img, first); return c, r * (1.0 if stage == 0 else 0.5), l
        return s._fwd(P, B, img, first)

    def _fwd(s, P, B, img, first):
        P["img"] = P["img0"] if (STORED and first) else (cv_crops(P["g_np"], B) if CVCROP else roi_crops(img, B)); return V1.PRT.forward(s, P)


def build(z, img_np, dev, aug=False):
    """Returns (P dict, page ink tensor, annotation boxes G)."""
    W, H = z["WH"]; B, L, TX, G = z["B"].copy(), z["L"].copy(), z["TX"].copy(), z["G"].copy()
    keep = np.ones(len(B), bool); lk = np.ones(len(L), bool); tk = np.ones(len(TX), bool); fx = fy = False; ink = 1 - img_np.astype(np.float32) / 255
    if aug:
        fx, fy = random.random() < 0.5, random.random() < 0.5
        if random.random() < 0.5:
            ww, hh = W * random.uniform(0.55, 1), H * random.uniform(0.55, 1); x0, y0 = random.uniform(0, W - ww), random.uniform(0, H - hh)
            inw = lambda b: ((b[:, 0] + b[:, 2]) / 2 >= x0) & ((b[:, 0] + b[:, 2]) / 2 <= x0 + ww) & ((b[:, 1] + b[:, 3]) / 2 >= y0) & ((b[:, 1] + b[:, 3]) / 2 <= y0 + hh)
            keep = inw(B); lk = inw(L) if len(L) else lk; tk = inw(TX) if len(TX) else tk
            if keep.sum() < 5: keep[:] = True; lk[:] = True; tk[:] = True
        if JIT:   # candidate box jitter (optional)
            bw, bh = B[:, 2] - B[:, 0], B[:, 3] - B[:, 1]; B = B + np.random.uniform(-JIT, JIT, B.shape) * np.stack([bw, bh, bw, bh], 1)
    def flip(b, axis, size):
        b = b.copy(); i0, i1 = (0, 2) if axis == 0 else (1, 3); b[:, [i0, i1]] = size - b[:, [i1, i0]]; return b
    for f, ax, sz in ((fx, 0, W), (fy, 1, H)):
        if not f: continue
        B = flip(B, ax, sz); G = flip(G, ax, sz) if len(G) else G
        if len(L): L[:, :4] = flip(L[:, :4], ax, sz)
        if len(TX): TX[:, :4] = flip(TX[:, :4], ax, sz)
        ink = ink[:, ::-1] if ax == 0 else ink[::-1, :]
    t = lambda a: torch.tensor(np.ascontiguousarray(a), dtype=torch.float32, device=dev)
    cr = z["crops"].astype(np.float32) / 255
    if fx: cr = cr[:, :, ::-1]
    if fy: cr = cr[:, ::-1, :]
    img0 = np.stack([cr, V1.make_mask(B, cr.shape[-1]), cr], 1)[keep]
    P = {"g_np": np.ascontiguousarray(((1 - ink) * 255).astype(np.uint8)), "img0": t(img0), "V": t(z["V"][keep]), "L": t(L[lk]), "TX": t(TX[tk]), "sc": 3300 / max(W, H), "S": float(max(W, H)), "ly": t(z["ly"][lk]),
         "det": t(z["det"][keep]) if "det" in z else None, "keep": keep}
    return P, t(B[keep]), t(ink)[None, None], G


PIPEW = float(os.environ.get("REL_PIPEW", 0))   # REL_PIPEW=w: a candidate whose box touches a reference pipe line (gt_lines, within
                                               # 3 px) weighs 1 + w in the classification loss: the decisions that change the graph


def pipe_touch(n, B):
    """1 for the candidate boxes B that a reference pipe segment of page n touches (within 3 px)."""
    sys.path.insert(0, os.path.join(cfg.RELEASE, "experiments", "eval")); import score as S
    L = np.array(S.Dataset(cfg.RELEASE).gt_lines(n), float).reshape(-1, 4); out = np.zeros(len(B), np.float32)
    if not len(L) or not len(B): return out
    x0, y0, x1, y1 = np.minimum(L[:, 0], L[:, 2]), np.minimum(L[:, 1], L[:, 3]), np.maximum(L[:, 0], L[:, 2]), np.maximum(L[:, 1], L[:, 3])
    for i, b in enumerate(B):
        out[i] = float(np.any((x1 >= b[0] - 3) & (x0 <= b[2] + 3) & (y1 >= b[1] - 3) & (y0 <= b[3] + 3)))
    return out


def page_classes(n):
    """Class index (order of symbol_classes/classes.csv) of every annotation box of the page, in the order of G (box_id)."""
    import csv
    root = os.path.join(cfg.RELEASE, "symbol_classes"); names = [r["class"] for r in csv.DictReader(open(f"{root}/classes.csv"))]
    rows = {int(r["box_id"]): names.index(r["class"]) for r in csv.DictReader(open(f"{root}/symbol_classes.csv")) if r["page"] in (n, n[7:])}
    return np.array([rows[i] for i in range(len(rows))], np.int64)


def class_loss(model, B, G, cls, dev):
    """Cross-entropy of the class head on the candidates with IoU >= 0.5 to an annotation box."""
    Bn = B.detach().cpu().numpy()
    if not len(Bn) or not len(G): return 0
    from rescore_pool import iou_mat
    io = iou_mat(Bn, np.asarray(G, float).reshape(-1, 4))[0]; j = io.argmax(1); ok = io.max(1) >= 0.5
    if not ok.any(): return 0
    logits = model.cls(model._last_xc[torch.tensor(ok, device=dev)])
    return Fn.cross_entropy(logits, torch.tensor(cls[j[ok]], device=dev))


def stage_loss(c, r, B, G, dev, cw=None):
    y, tgt, has = one2one(B.detach().cpu().numpy(), G); w = np.ones(len(y), np.float32) if cw is None else 1 + PIPEW * cw
    SW = float(os.environ.get("REL_SIZEW", 0))   # REL_SIZEW=2: weight 1 + SW for candidates whose long side is >= 160 px (large equipment)
    if SW: Bn = B.detach().cpu().numpy(); w = w * (1 + SW * (np.maximum(Bn[:, 2] - Bn[:, 0], Bn[:, 3] - Bn[:, 1]) >= 160))
    y, tgt, has, w = (torch.tensor(a, device=dev) for a in (y, tgt, has, w))
    loss = Fn.binary_cross_entropy_with_logits(c, y, weight=w, pos_weight=torch.tensor(2.0, device=dev)); m = has > 0
    if m.any(): loss = loss + 2 * Fn.smooth_l1_loss(r[m], V1.deltas(B[m], tgt[m]), beta=0.05)
    return loss


def refine(B, r):
    """Move the four sides by the deltas; keep boxes valid (width/height >= 30% of original, not flipped)."""
    w, h = (B[:, 2] - B[:, 0]).clamp(min=1), (B[:, 3] - B[:, 1]).clamp(min=1)
    x0, y0, x1, y1 = B[:, 0] + r[:, 0] * w, B[:, 1] + r[:, 1] * h, B[:, 2] + r[:, 2] * w, B[:, 3] + r[:, 3] * h
    cx, cy = (x0 + x1) / 2, (y0 + y1) / 2; nw = torch.maximum(x1 - x0, 0.3 * w); nh = torch.maximum(y1 - y0, 0.3 * h)
    return torch.stack([cx - nw / 2, cy - nh / 2, cx + nw / 2, cy + nh / 2], 1)


@torch.no_grad()
def predict(model, z, img_np, dev, stages):
    model.eval(); outs = []
    flips = [(False, False), (True, False)] + ([(False, True), (True, True)] if int(os.environ.get("REL_TTA", 2)) >= 4 else [])   # REL_TTA=4: up-down flips as well
    for fx, fy in flips:
        P, B, img, _ = build(z, img_np, dev)
        W, H = float(z["WH"][0]), float(z["WH"][1])
        if fx:   # flipped pass: flip boxes / page ink / full-page grayscale for OpenCV / precomputed crops all together
            B = torch.stack([W - B[:, 2], B[:, 1], W - B[:, 0], B[:, 3]], 1); img = img.flip(3)
            P = dict(P); P["g_np"] = np.ascontiguousarray(P["g_np"][:, ::-1]); P["img0"] = P["img0"].flip(3)
            for k in ("L", "TX"):
                if len(P[k]): P[k] = torch.cat([torch.stack([W - P[k][:, 2], P[k][:, 1], W - P[k][:, 0], P[k][:, 3]], 1), P[k][:, 4:]], 1)
        if fy:   # the same up-down
            B = torch.stack([B[:, 0], H - B[:, 3], B[:, 2], H - B[:, 1]], 1); img = img.flip(2)
            P = dict(P); P["g_np"] = np.ascontiguousarray(P["g_np"][::-1, :]); P["img0"] = P["img0"].flip(2)
            for k in ("L", "TX"):
                if len(P[k]): P[k] = torch.cat([torch.stack([P[k][:, 0], H - P[k][:, 3], P[k][:, 2], H - P[k][:, 1]], 1), P[k][:, 4:]], 1)
        Bc = B; ps, bs = [], []
        for st in range(stages):
            c, r, _ = model.tokens_forward(P, Bc, img, first=(st == 0), stage=st); Bc = refine(Bc, r.clamp(-1, 1)); ps.append(torch.sigmoid(c)); bs.append(Bc)
        # inference combination (Cascade R-CNN style): CASC = last (last-pass score+box) / avg_last (mean score over passes+last box) / avg_first (mean score+first-pass box) / last_first (last score+first-pass box)
        mode = os.environ.get("REL_CASC", "last")
        p = ps[-1] if mode in ("last", "last_first") else torch.stack(ps).mean(0); Bo = bs[0] if mode in ("avg_first", "last_first") else bs[-1]
        if fx: Bo = torch.stack([W - Bo[:, 2], Bo[:, 1], W - Bo[:, 0], Bo[:, 3]], 1)
        if fy: Bo = torch.stack([Bo[:, 0], H - Bo[:, 3], Bo[:, 2], H - Bo[:, 1]], 1)
        outs.append((p.cpu().numpy(), Bo.cpu().numpy()))
    return np.mean([o[0] for o in outs], 0), np.mean([o[1] for o in outs], 0)


def train_fold(k, dev, tag, flags):
    """k = "all": train on all 65 pages (A+B), predict real4 (final model)."""
    if os.path.islink(f"{OUTD}/{tag}_fold{k}.pt"): sys.exit(f"{OUTD}/{tag}_fold{k}.pt is a link (to another tag's model); use a new tag")   # never write through a link
    sd0 = (99 if k == "all" else 77 if k == "full" else k) + 100 * int(os.environ.get("REL_SEED", 0)); torch.manual_seed(sd0); random.seed(sd0); np.random.seed(sd0)   # REL_SEED: rerun with a different random seed
    ST = int(([f.split("=")[1] for f in flags if f.startswith("stages=")] or [2])[0])
    if k == "all":
        tr = sp["A_train"] + sp["B_test"]; te = []; test_pages = sorted(os.path.basename(f)[:-4] for f in glob.glob(f"{HERE}/real4/real4_*.png"))
    elif k == "full":                                   # the final model: all 40 training pages, predicting the test pages
        tr = sp["A_train"]; te = []; test_pages = sp["B_test"]
    else:
        F5 = V1.folds5(); tr = [n for i, f in enumerate(F5) if i != k for n in f]; te = F5[k]; test_pages = sp["B_test"]
    Z = {n: V1.load(n) for n in tr + te + test_pages}; IM = {n: page_img(n) for n in Z}
    model = PRT2(use_det="det" in flags, nview=int(os.environ.get("REL_NVIEW", 7)), use_line="noline" not in flags, use_text="notext" not in flags).to(dev)
    if "wpre" in flags:
        sd = torch.load(cfg.crop_encoder(os.environ.get('REL_PRE')), map_location=dev)
        model.cnn.load_state_dict({kk: v for kk, v in sd.items() if not kk.startswith("fc.")}, strict=False)
    cnn_p = [p for n_, p in model.named_parameters() if n_.startswith("cnn.")]; rest = [p for n_, p in model.named_parameters() if not n_.startswith("cnn.")]
    EP = int(os.environ.get("REL_EP", 60)); steps = EP * len(tr)
    PW = {n: pipe_touch(n, Z[n]["B"]) for n in tr} if PIPEW > 0 else {}
    CL = {n: page_classes(n) for n in tr} if CLSW else {}
    opt = torch.optim.AdamW([{"params": cnn_p, "lr": 2e-4}, {"params": rest, "lr": 4e-4}], weight_decay=1e-4)
    sch = torch.optim.lr_scheduler.OneCycleLR(opt, [2e-4, 4e-4], total_steps=steps, pct_start=0.08); t0 = time.time()
    EMA = float(os.environ.get("REL_EMA", 0))   # REL_EMA=0.998: exponential moving average of the weights of this one model, used at the end
    import copy; ema = copy.deepcopy(model).eval() if EMA else None
    for ep in range(EP):
        model.train(); tot = 0
        for n in random.sample(tr, len(tr)):
            P, B, img, G = build(Z[n], IM[n], dev, aug=True); loss = 0; Bc = B
            for st in range(ST):
                c, r, l = model.tokens_forward(P, Bc, img, first=(st == 0), stage=st); loss = loss + stage_loss(c, r, Bc, G, dev, PW[n][P["keep"]] if n in PW else None)
                if CLSW: loss = loss + CLSW * class_loss(model, Bc, G, CL[n], dev)
                if st == 0 and l is not None:
                    lm = P["ly"] >= 0
                    if lm.any(): loss = loss + 0.3 * Fn.binary_cross_entropy_with_logits(l[lm], P["ly"][lm])
                Bc = refine(Bc, r.clamp(-1, 1)).detach()
            opt.zero_grad(); loss.backward(); torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0); opt.step(); sch.step(); tot += loss.item()
            if ema is not None:
                with torch.no_grad():
                    for pe, pm in zip(ema.parameters(), model.parameters()): pe.mul_(EMA).add_(pm.detach(), alpha=1 - EMA)
                    for be, bm in zip(ema.buffers(), model.buffers()): be.copy_(bm)
        if ep % 10 == 9 or ep == EP - 1: print(f"[fold {k}] ep {ep + 1}/{EP} loss {tot / len(tr):.4f} {time.time() - t0:.0f}s", flush=True)
    if ema is not None: model = ema
    torch.save(model.state_dict(), f"{OUTD}/{tag}_fold{k}.pt")
    res = {n: predict(model, Z[n], IM[n], dev, ST) for n in te + test_pages}
    np.save(f"{OUTD}/{tag}_fold{k}.npy", res, allow_pickle=True); print(f"FOLD_DONE {k}", flush=True)


def evaluate(tag):
    from rescore_pool import select
    R = {}; B5 = {}
    for k in range(5):
        for n, v in np.load(f"{OUTD}/{tag}_fold{k}.npy", allow_pickle=True).item().items():
            (B5.setdefault(n, []).append(v) if n in sp["B_test"] else R.__setitem__(n, v))
    pb = {n: (np.mean([v[0] for v in B5[n]], 0), np.mean([v[1] for v in B5[n]], 0)) for n in B5}
    G = {n: list(V1.load(n)["G"]) for n in list(R) + list(pb)}
    grid = [(t, nt, ct) for t in (0.1, 0.15, 0.2, 0.25, 0.3, 0.35, 0.4, 0.5, 0.6) for nt in (0.3, 0.5, 0.7, 1.01) for ct in (0.6, 0.8, 1.01)]
    acc = [np.mean([f1(select(list(R[n][1]), R[n][0], *g), G[n]) for n in sp["A_train"]]) for g in grid]; i = int(np.argmax(acc))
    b = np.mean([f1(select(list(pb[n][1]), pb[n][0], *grid[i]), G[n]) for n in sp["B_test"]])
    print(f"{tag} selected on A: A {acc[i]:.4f} -> B {b:.4f}  {grid[i]}")
    json.dump({"A": float(acc[i]), "B": float(b), "cfg": grid[i]}, open(f"{OUTD}/{tag}_eval.json", "w"))


OUTTAG = None


def repredict(tag, flags):
    """Re-predict with the saved per-fold models (no retraining needed when fixing prediction bugs)."""
    ST = int(([f.split("=")[1] for f in flags if f.startswith("stages=")] or [2])[0]); dev = "cuda:0"; F5 = V1.folds5()
    for k in range(5):
        model = PRT2(use_det="det" in flags, nview=int(os.environ.get("REL_NVIEW", 7)), use_line="noline" not in flags, use_text="notext" not in flags).to(dev); model.load_state_dict(torch.load(f"{OUTD}/{tag}_fold{k}.pt", map_location=dev))
        pages = F5[k] + sp["B_test"]; res = {n: predict(model, V1.load(n), page_img(n), dev, ST) for n in pages}
        np.save(f"{OUTD}/{OUTTAG}_fold{k}.npy", res, allow_pickle=True); print("REPRED", k, flush=True)


if __name__ == "__main__":
    if sys.argv[1] == "repredict":
        OUTTAG = sys.argv[2] + os.environ.get("REL_OUTSUF", ""); repredict(sys.argv[2], sys.argv[3:]); evaluate(OUTTAG); sys.exit()
    if sys.argv[1] == "fold": train_fold(sys.argv[2] if sys.argv[2] in ("all", "full") else int(sys.argv[2]), f"cuda:{sys.argv[3]}", sys.argv[4], sys.argv[5:])
    else: evaluate(sys.argv[2])
