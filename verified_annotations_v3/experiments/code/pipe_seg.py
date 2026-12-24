"""Direction 2: learned pipe segmentation. Target = ink pixels on human-verified pipes of A pages (cfg.LINES: the line layer of the connectivity, solid and dashed); loss only on ink pixels (blank pixels are trivially not pipe).
Network: ResNet18 encoder + U-Net decoder, trained on 512 tiles at native resolution, full-page sliding-window inference.
Cross-fitting: A1 model predicts A2 pages, A2 model predicts A1 pages, B uses the average of both.  Output results/pipe_seg/<page>.png (pipe prob x255, nonzero only on ink)
  python pipe_seg.py train <A1|A2> <gpu>
  python pipe_seg.py predict <gpu>
With PIPE_FOLDS=4 the folds are those of the detectors (detectors_4folds.json): model -F<k> is trained on the training
pages outside fold k and predicts fold k; model A is trained on all 40 training pages and predicts the test pages.
  PIPE_FOLDS=4 python pipe_seg.py train <-F0|-F1|-F2|-F3|A> <gpu>;  PIPE_FOLDS=4 python pipe_seg.py predict <gpu>
  PIPE_EXT=WORK/ext_pipes PIPE_FOLDS=4 python pipe_seg.py train ext <gpu>     # pretraining on the external pages (ext_pipes.py)
  PIPE_INIT=WORK/pipe_seg<tag>/unet_ext.pt ... train <fold> <gpu>               # then each model starts from it
  python pipe_seg.py check            # compare with human pipes (held-out half), vs rule-based extraction"""
import glob, json, os, sys, random
import cfg
import cv2, numpy as np, torch, torch.nn as nn, torch.nn.functional as Fn, torchvision
HERE = os.path.dirname(os.path.abspath(__file__)); sys.path.insert(0, HERE)
from selfsim import SRC, sp
LV = cfg.LINES; TAG = os.environ.get("PIPE_TAG", ""); OUT = f"{cfg.WORK}/pipe_seg{TAG}"; os.makedirs(OUT, exist_ok=True)
ROTAUG = os.environ.get("PIPE_ROTAUG") == "1"     # also rotate half of the training tiles by a random angle in [-45, 45] degrees
APPAUG = os.environ.get("PIPE_AUG") == "1"        # appearance augmentation of the training tiles: scale, ink darkness, blur, noise (23 December 2026)


def app_aug(a, c, cx, cy, hm, T):
    """Random scale (zoom in 1-1.4 or out 0.75-1 with a white border), ink darkness (lighter or darker strokes), slight blur
    and noise; the ink mask is recomputed from the new tile and the pipe target kept on the ink."""
    if random.random() < 0.5:
        sc = random.uniform(0.75, 1.4)
        if sc >= 1:
            q = int(round(T / sc)); o0, o1 = random.randint(0, T - q), random.randint(0, T - q)
            rs = lambda v, it: cv2.resize(np.ascontiguousarray(v[o0:o0 + q, o1:o1 + q]), (T, T), interpolation=it)
            a, c, cx, cy, hm = rs(a, cv2.INTER_LINEAR), rs(c.astype(np.uint8), cv2.INTER_NEAREST), rs(cx, cv2.INTER_LINEAR), rs(cy, cv2.INTER_LINEAR), rs(hm, cv2.INTER_LINEAR)
        else:
            q = int(round(T * sc)); o0, o1 = (T - q) // 2, (T - q) // 2
            def ps(v, it, fill):
                out = np.full((T, T) + v.shape[2:], fill, v.dtype); out[o0:o0 + q, o1:o1 + q] = cv2.resize(np.ascontiguousarray(v), (q, q), interpolation=it).reshape((q, q) + v.shape[2:]); return out
            cxs, cys = cv2.resize(np.ascontiguousarray(cx), (q, q)), cv2.resize(np.ascontiguousarray(cy), (q, q))
            a, c, hm = ps(a, cv2.INTER_AREA, 255), ps(c.astype(np.uint8), cv2.INTER_NEAREST, 0), ps(hm, cv2.INTER_AREA, 0)
            cx = cv2.copyMakeBorder(cxs, o0, T - q - o0, o1, T - q - o1, cv2.BORDER_REPLICATE); cy = cv2.copyMakeBorder(cys, o0, T - q - o0, o1, T - q - o1, cv2.BORDER_REPLICATE)
        if hm.ndim == 2: hm = hm[:, :, None]
    a = a.astype(np.float32)
    if random.random() < 0.5: a = 255 - (255 - a) * random.uniform(0.7, 1.2)          # lighter or darker strokes
    if random.random() < 0.3: a = cv2.GaussianBlur(a, (0, 0), random.uniform(0.3, 1.0))
    if random.random() < 0.3: a = a + np.random.normal(0, random.uniform(2, 8), a.shape)
    a = np.clip(a, 0, 255).astype(np.uint8); b = (a < 160).astype(np.uint8)
    return a, b, (c.astype(bool) & b.astype(bool)), cx.astype(np.float32), cy.astype(np.float32), hm.astype(np.float32)
FOLD4 = os.environ.get("PIPE_FOLDS") == "4"
COORD = os.environ.get("PIPE_COORD") == "1"   # input channels 2 and 3: the pixel's position on the page (x / W, y / H) instead of copies of the ink
TT, IT_ = int(os.environ.get("PIPE_T", 512)), int(os.environ.get("PIPE_IT", 4000))     # training tile size and iterations
ENC = os.environ.get("PIPE_ENC", "18")      # encoder: ResNet 18, 34 or 50, cnxt (ConvNeXt-Tiny) or cnxs (ConvNeXt-Small)
JCT = os.environ.get("PIPE_JCT") == "1"      # three more output maps: line ends, branch junctions (3+ links) and the points where a
NOUT = 4 if JCT else 1                       # pipe meets a symbol, from the reference graphs (topology_verified/<page>.json); Gaussian targets
TTA = [(0, False), (0, True), (2, False), (2, True), (1, False), (1, True), (3, False), (3, True)]
TTA_N = int(os.environ.get("PIPE_TTA", 1))    # 1: no test-time augmentation; 2, 4 or 8 of the eight rotations / flips
FOLDS = json.load(open(cfg.FOLDS_DET if FOLD4 else cfg.FOLDS_PIPE))


CLD = float(os.environ.get("PIPE_CLDICE", 0))     # PIPE_CLDICE=w: add w x the clDice loss (soft skeletons, Shit et al. 2021) for connected lines


def soft_skel(x, it=5):
    """Soft skeleton of a probability map (B, H, W) by iterated min / max pooling (clDice)."""
    x = x.unsqueeze(1)
    ero = lambda a: torch.min(-Fn.max_pool2d(-a, (3, 1), 1, (1, 0)), -Fn.max_pool2d(-a, (1, 3), 1, (0, 1)))
    opn = lambda a: Fn.max_pool2d(ero(a), 3, 1, 1)
    sk = Fn.relu(x - opn(x))
    for _ in range(it):
        x = ero(x); d = Fn.relu(x - opn(x)); sk = sk + Fn.relu(d - sk * d)
    return sk.squeeze(1)


def cldice(p, y):
    sp, sy = soft_skel(p), soft_skel(y)
    tprec = ((sp * y).sum() + 1) / (sp.sum() + 1); tsens = ((sy * p).sum() + 1) / (sy.sum() + 1)
    return 1 - 2 * tprec * tsens / (tprec + tsens)


class UNet(nn.Module):
    def __init__(s):
        super().__init__()
        def up(i, o): return nn.Sequential(nn.Conv2d(i, o, 3, padding=1), nn.BatchNorm2d(o), nn.ReLU(inplace=True), nn.Conv2d(o, o, 3, padding=1), nn.BatchNorm2d(o), nn.ReLU(inplace=True))
        if ENC in ("cnxt", "cnxs"):  # ConvNeXt-Tiny / -Small encoder (strides 4-32) and a small stride-2 stem for the finest skip
            f = (torchvision.models.convnext_small(weights="IMAGENET1K_V1") if ENC == "cnxs" else torchvision.models.convnext_tiny(weights="IMAGENET1K_V1")).features
            s.l0 = nn.Sequential(nn.Conv2d(3, 64, 3, 2, 1), nn.BatchNorm2d(64), nn.ReLU(inplace=True), nn.Conv2d(64, 64, 3, 1, 1), nn.BatchNorm2d(64), nn.ReLU(inplace=True))
            s.l1, s.l2, s.l3, s.l4 = f[0:2], f[2:4], f[4:6], f[6:8]; C = (64, 96, 192, 384, 768)
        else:
            r = {"50": lambda: torchvision.models.resnet50(weights="IMAGENET1K_V2"), "34": lambda: torchvision.models.resnet34(weights="IMAGENET1K_V1")}.get(ENC, lambda: torchvision.models.resnet18(weights="IMAGENET1K_V1"))()
            s.l0 = nn.Sequential(r.conv1, r.bn1, r.relu); s.l1 = nn.Sequential(r.maxpool, r.layer1); s.l2, s.l3, s.l4 = r.layer2, r.layer3, r.layer4
            C = (64, 256, 512, 1024, 2048) if ENC == "50" else (64, 64, 128, 256, 512)
        s.d3, s.d2, s.d1, s.d0 = up(C[4] + C[3], 256), up(256 + C[2], 128), up(128 + C[1], 64), up(64 + C[0], 32)
        s.head = nn.Sequential(nn.Conv2d(32 + 1, 16, 3, padding=1), nn.ReLU(inplace=True), nn.Conv2d(16, NOUT, 1))
    def forward(s, x):
        x0 = s.l0(x); x1 = s.l1(x if ENC in ("cnxt", "cnxs") else x0); x2 = s.l2(x1); x3 = s.l3(x2); x4 = s.l4(x3)
        u = lambda a, b: torch.cat([Fn.interpolate(a, size=b.shape[-2:], mode="bilinear", align_corners=False), b], 1)
        y = s.d3(u(x4, x3)); y = s.d2(u(y, x2)); y = s.d1(u(y, x1)); y = s.d0(u(y, x0))
        y = Fn.interpolate(y, size=x.shape[-2:], mode="bilinear", align_corners=False)
        out = s.head(torch.cat([y, x[:, :1]], 1)); return out.squeeze(1) if NOUT == 1 else out


def page(n):
    g = cv2.imread(glob.glob(f"{SRC}/{glob.escape(n)}.*")[0], 0); return g, (g < 160).astype(np.uint8)


def target(n, g, ink):
    sc = 3300 / max(g.shape); m = np.zeros_like(g, np.uint8)
    for x0, y0, x1, y1 in cfg.lines(n): cv2.line(m, (int(x0), int(y0)), (int(x1), int(y1)), 1, max(5, int(9 / sc)))
    return m & ink


def to_in(g, cx=None, cy=None):   # gray -> 3-channel [0,1] tensor; with PIPE_COORD the page-position maps as channels 2 and 3
    a = 1 - g.astype(np.float32) / 255
    return np.stack([a, cx, cy]).astype(np.float32) if COORD else np.stack([a, a, a])


def coords(x0, y0, h, w, W, H):
    return np.tile(((x0 + np.arange(w)) / W).astype(np.float32), (h, 1)), np.tile(((y0 + np.arange(h)) / H).astype(np.float32)[:, None], (1, w))


def jpoints(n):
    """[(x, y, kind)] of the reference graph: kind 0 a line end (junction with one link), 1 a branch (3 or more links),
    2 the end of a link at a symbol."""
    d = json.load(open(os.path.join(cfg.RELEASE, "topology_verified", n + ".json"))); deg = {}
    for l in d["links"]:
        for k in (l["source"], l["target"]): deg[k] = deg.get(k, 0) + 1
    out = [(j["xy"][0], j["xy"][1], 0 if deg.get(j["id"], 0) == 1 else 1) for j in d["junctions"] if deg.get(j["id"], 0) in (1,) or deg.get(j["id"], 0) >= 3]
    for l in d["links"]:
        if not l.get("path"): continue
        if isinstance(l["source"], int): out.append((l["path"][0][0], l["path"][0][1], 2))
        if isinstance(l["target"], int): out.append((l["path"][-1][2], l["path"][-1][3], 2))
    return np.array(out, np.float32).reshape(-1, 3)


def heat(P, x0, y0, S, sig=3.0):
    """Gaussian maps (S x S x 3) of the points P inside the window."""
    h = np.zeros((S, S, 3), np.float32); r = int(3 * sig)
    yy, xx = np.mgrid[-r:r + 1, -r:r + 1]; G = np.exp(-(xx * xx + yy * yy) / (2 * sig * sig))
    for x, y, k in P:
        cx, cy = int(round(x - x0)), int(round(y - y0))
        if -r <= cx < S + r and -r <= cy < S + r:
            a0, a1, b0, b1 = max(0, cy - r), min(S, cy + r + 1), max(0, cx - r), min(S, cx + r + 1)
            if a1 > a0 and b1 > b0:
                h[a0:a1, b0:b1, int(k)] = np.maximum(h[a0:a1, b0:b1, int(k)], G[a0 - cy + r:a1 - cy + r, b0 - cx + r:b1 - cx + r])
    return h


def train(name, dev):
    random.seed(0); torch.manual_seed(0)
    if not FOLD4: pages = FOLDS[name]
    elif name in ("A", "ext"): pages = list(sp["A_train"])
    else: pages = [n for n in sp["A_train"] if n not in FOLDS[name[1:]]]
    D = []
    if name == "ext":            # PIPE_EXT: pretraining on the external pages of ext_pipes.py only (no page of this release)
        for f in sorted(glob.glob(f"{os.environ['PIPE_EXT']}/*_t.png")):
            g = cv2.imread(f[:-6] + ".png", 0); t = (cv2.imread(f, 0) > 0).astype(np.uint8); D.append((g, (g < 160).astype(np.uint8), t, None))
        pages = []
    for n in pages:
        g, ink = page(n); D.append((g, ink, target(n, g, ink), jpoints(n) if JCT else None))
    m = UNet().to(dev)
    if os.environ.get("PIPE_INIT"): m.load_state_dict(torch.load(os.environ["PIPE_INIT"], map_location=dev))   # e.g. the model pretrained with PIPE_EXT
    opt = torch.optim.AdamW(m.parameters(), 3e-4, weight_decay=1e-4); IT = IT_; bs = int(os.environ.get("PIPE_BS", 8)); T = TT
    sch = torch.optim.lr_scheduler.OneCycleLR(opt, 3e-4, total_steps=IT)
    for it in range(IT):
        xs, ys, ws, hs = [], [], [], []
        for _ in range(bs):
            g, ink, t, JP = random.choice(D); H, W = g.shape
            rot = ROTAUG and random.random() < 0.5; S = int(T * 1.45) if rot else T      # a larger window, rotated, then cut to T
            for _ in range(20):          # prefer tiles with ink
                y0, x0 = random.randint(0, H - S), random.randint(0, W - S)
                if ink[y0:y0 + S, x0:x0 + S].mean() > 0.01: break
            a, b, c = g[y0:y0 + S, x0:x0 + S], ink[y0:y0 + S, x0:x0 + S], t[y0:y0 + S, x0:x0 + S]; cx, cy = coords(x0, y0, S, S, W, H)
            hm = heat(JP, x0, y0, S) if JCT else np.zeros((S, S, 3), np.float32)
            if rot:
                M = cv2.getRotationMatrix2D((S / 2, S / 2), random.uniform(-45, 45), 1.0); o = (S - T) // 2
                a = cv2.warpAffine(a, M, (S, S), flags=cv2.INTER_LINEAR, borderValue=255)[o:o + T, o:o + T]
                c = cv2.warpAffine(c, M, (S, S), flags=cv2.INTER_NEAREST, borderValue=0)[o:o + T, o:o + T]
                cx, cy = (cv2.warpAffine(v, M, (S, S), flags=cv2.INTER_LINEAR, borderMode=cv2.BORDER_REPLICATE)[o:o + T, o:o + T] for v in (cx, cy))
                hm = cv2.warpAffine(hm, M, (S, S), flags=cv2.INTER_LINEAR, borderValue=0)[o:o + T, o:o + T]
                b = (a < 160).astype(np.uint8); c = c & b
            k = random.randint(0, 3); a, b, c, cx, cy, hm = (np.rot90(v, k) for v in (a, b, c, cx, cy, hm))
            if random.random() < 0.5: a, b, c, cx, cy, hm = (v[:, ::-1] for v in (a, b, c, cx, cy, hm))
            if APPAUG: a, b, c, cx, cy, hm = app_aug(*(np.ascontiguousarray(v) for v in (a, c, cx, cy, hm)), T)
            hs.append(np.ascontiguousarray(hm.transpose(2, 0, 1)))
            xs.append(to_in(np.ascontiguousarray(a), np.ascontiguousarray(cx), np.ascontiguousarray(cy))); ys.append(c.astype(np.float32)); ws.append(b.astype(np.float32))
        x = torch.tensor(np.array(xs), device=dev); y = torch.tensor(np.array(ys), device=dev); w = torch.tensor(np.array(ws), device=dev)
        z = m(x); zp = z[:, 0] if JCT else z
        loss = (Fn.binary_cross_entropy_with_logits(zp, y, reduction="none") * w).sum() / w.sum().clamp(min=1)
        if CLD: loss = loss + CLD * cldice(torch.sigmoid(zp) * w, y)
        if JCT:
            h = torch.tensor(np.array(hs), device=dev)
            loss = loss + (Fn.binary_cross_entropy_with_logits(z[:, 1:], h, reduction="none") * (1 + 50 * h)).mean()
        opt.zero_grad(); loss.backward(); opt.step(); sch.step()
        if it % 500 == 499: print(f"[{name}] it {it + 1}/{IT} loss {loss.item():.4f}", flush=True)
    torch.save(m.state_dict(), f"{OUT}/unet_{name}.pt"); print("PIPE_TRAIN_DONE", name, flush=True)


@torch.no_grad()
def infer(m, g, dev, T=1024, S=896, heads=False):
    """The pipe probability (H x W); with heads=True and PIPE_JCT also the three junction maps (3 x H x W)."""
    H, W = g.shape; acc = np.zeros((NOUT, H, W), np.float32); cnt = np.zeros((H, W), np.float32)
    ys = list(range(0, max(1, H - T), S)) + [max(0, H - T)]; xs = list(range(0, max(1, W - T), S)) + [max(0, W - T)]
    for y0 in sorted(set(ys)):
        for x0 in sorted(set(xs)):
            a = g[y0:y0 + T, x0:x0 + T]; h, w = a.shape; inp = to_in(a, *coords(x0, y0, h, w, W, H)); p = 0
            for k, fl in TTA[:TTA_N]:          # PIPE_TTA: mean over rotations / flips of the window (coordinates move with the pixels)
                t = np.rot90(inp, k, axes=(1, 2)); t = t[:, :, ::-1] if fl else t
                o = torch.sigmoid(m(torch.tensor(np.ascontiguousarray(t)[None], device=dev)))[0].cpu().numpy().reshape(NOUT, *t.shape[1:])
                o = o[:, :, ::-1] if fl else o; p = p + np.rot90(o, -k, axes=(1, 2))
            p = p / TTA_N
            acc[:, y0:y0 + h, x0:x0 + w] += p; cnt[y0:y0 + h, x0:x0 + w] += 1
    acc /= np.maximum(cnt, 1)
    return (acc[0], acc[1:]) if heads and JCT else acc[0]


if __name__ == "__main__":
    if sys.argv[1] == "train": train(sys.argv[2], f"cuda:{sys.argv[3]}")
    elif sys.argv[1] == "predict":
        dev = f"cuda:{sys.argv[2]}"; M = {}
        for k in (["-" + f for f in FOLDS] + ["A"] if FOLD4 else ("A1", "A2")):
            M[k] = UNet().to(dev).eval(); M[k].load_state_dict(torch.load(f"{OUT}/unet_{k}.pt", map_location=dev))
        for n in sp["A_train"] + sp["B_test"]:
            g, ink = page(n)
            if FOLD4: use = [next(("-" + f for f in FOLDS if n in FOLDS[f]), "A")]
            else: use = ["A2"] if n in FOLDS["A1"] else (["A1"] if n in FOLDS["A2"] else ["A1", "A2"])
            R = [infer(M[k], g, dev, heads=True) for k in use]
            p = np.mean([r[0] if JCT else r for r in R], 0) * ink
            cv2.imwrite(f"{OUT}/{n}.png", (p * 255).astype(np.uint8))
            if JCT: cv2.imwrite(f"{OUT}/{n}_jct.png", (np.mean([r[1] for r in R], 0).transpose(1, 2, 0) * 255).astype(np.uint8))   # B end, G branch, R symbol
        print("PIPE_PRED_DONE", flush=True)
    else:
        from structure import segments
        res = {"learned": [], "rule": []}
        for n in sp["A_train"]:
            g, ink = page(n); t = target(n, g, ink); pr = cv2.imread(f"{OUT}/{n}.png", 0) >= 128; sc = 3300 / max(g.shape)
            H_, V_, _ = segments(g, sc); rule = np.zeros_like(ink)
            for x0, x1, y, th in H_: rule[int(y - th / 2):int(y + th / 2) + 1, int(x0):int(x1) + 1] = 1
            for y0, y1, x, th in V_: rule[int(y0):int(y1) + 1, int(x - th / 2):int(x + th / 2) + 1] = 1
            rule &= ink
            for k, p in (("learned", pr), ("rule", rule.astype(bool))):
                tp = (p & (t > 0)).sum(); res[k].append((tp / max(1, p.sum()), tp / max(1, (t > 0).sum())))
        for k, v in res.items():
            P, R = np.mean([a for a, b in v]), np.mean([b for a, b in v]); print(f"{k}: pipe pixels precision {P:.3f} recall {R:.3f} F1 {2 * P * R / max(1e-6, P + R):.3f}")
