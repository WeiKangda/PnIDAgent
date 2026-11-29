"""Task 2: the base detector (soup5) fine-tuned on the verified training pages.

The pages are scaled by the inference scale (1280 / 3300) and cut into 1280 px tiles; the tiles of the chosen pages are
used 3 times, together with 200 replay tiles from each of 4 datasets of soup5's own training data (their pseudo labels;
the 65 pages are not among them) and a small replay validation set. Fine-tuning from soup5: 20 epochs, SGD, lr 0.001.

  python finetune.py tiles                          # cut the 65 pages once
  python finetune.py build <name> <A|F0|F1|F2|F3>   # A = the 40 training pages; Fk = the training pages without fold k
  python finetune.py train <name> <gpu>
  python finetune.py predict <name> <gpu> <B|F0|F1|F2|F3>   # -> WORK/finetune/<name>_<pages>.json, boxes with score >= 0.50
"""
import glob, json, os, random, shutil, sys
from PIL import Image
import cfg
Image.MAX_IMAGE_PIXELS = None
TILES = f"{cfg.WORK}/datasets/ft_tiles"; OUT = f"{cfg.WORK}/finetune"; os.makedirs(OUT, exist_ok=True)
REPLAY = ["yolo_real31_repro", "yolo_quality", "yolo_apr26", "yolo_dpid_nuke"]
N_REPLAY_EACH, N_VAL_EACH, OVERSAMPLE = 200, 25, 3
sp = json.load(open(cfg.SPLIT)); F4 = json.load(open(cfg.FOLDS_DET))


def key(n): return n.replace(" ", "_")


def pages_of(which):
    if which == "A": return sp["A_train"]
    if which == "B": return sp["B_test"]
    if which.startswith("not_"): return [n for n in sp["A_train"] if n not in F4[which[4:]]]
    return F4[which]


def make_tiles():
    os.makedirs(f"{TILES}/images", exist_ok=True); os.makedirs(f"{TILES}/labels", exist_ok=True)
    S, T, STR = 1280 / 3300, 1280, 1024; n_t = 0
    for f in sorted(glob.glob(f"{cfg.LAB}/*.txt")):
        n = os.path.basename(f)[:-4]
        im = Image.open(f"{cfg.IMG}/{n}.png").convert("RGB"); W, H = im.size
        w2, h2 = max(1, round(W * S)), max(1, round(H * S)); im = im.resize((w2, h2), Image.LANCZOS)
        boxes = [[(cx - bw / 2) * w2, (cy - bh / 2) * h2, (cx + bw / 2) * w2, (cy + bh / 2) * h2]
                 for cx, cy, bw, bh in (map(float, l.split()[1:5]) for l in open(f) if l.strip())]
        xs = list(range(0, max(1, w2 - T) + 1, STR)); ys = list(range(0, max(1, h2 - T) + 1, STR))
        if xs[-1] + T < w2: xs.append(w2 - T)
        if ys[-1] + T < h2: ys.append(h2 - T)
        for x0 in xs:
            for y0 in ys:
                x0, y0 = max(0, x0), max(0, y0); tw, th = min(T, w2 - x0), min(T, h2 - y0); lines = []
                for b in boxes:
                    ix0, iy0, ix1, iy1 = max(b[0], x0), max(b[1], y0), min(b[2], x0 + tw), min(b[3], y0 + th)
                    if ix1 <= ix0 or iy1 <= iy0: continue
                    if (ix1 - ix0) * (iy1 - iy0) / max(1e-6, (b[2] - b[0]) * (b[3] - b[1])) < 0.6: continue   # mostly cut off: no label
                    lines.append(f"0 {((ix0 + ix1) / 2 - x0) / tw:.6f} {((iy0 + iy1) / 2 - y0) / th:.6f} {(ix1 - ix0) / tw:.6f} {(iy1 - iy0) / th:.6f}")
                tag = f"{key(n)}__{x0}_{y0}"
                im.crop((x0, y0, x0 + tw, y0 + th)).save(f"{TILES}/images/{tag}.jpg", quality=95)
                open(f"{TILES}/labels/{tag}.txt", "w").write("\n".join(lines) + ("\n" if lines else "")); n_t += 1
    print("tiles:", n_t)


def link(src_img, src_lab, dst_dir, name):
    d = f"{dst_dir}/images/train/{name}{os.path.splitext(src_img)[1]}"
    try: os.link(src_img, d)
    except OSError: shutil.copy(src_img, d)
    shutil.copy(src_lab, f"{dst_dir}/labels/train/{name}.txt")


def build(name, which):
    out = f"{cfg.WORK}/datasets/ft_{name}"; shutil.rmtree(out, ignore_errors=True)
    for s in ("train", "val"):
        for d in ("images", "labels"): os.makedirs(f"{out}/{d}/{s}")
    pages = pages_of("A" if which == "A" else "not_" + which); nv = 0
    for n in pages:
        for img in sorted(glob.glob(f"{TILES}/images/{glob.escape(key(n))}__*.jpg")):
            t = os.path.basename(img)[:-4]
            for k in range(OVERSAMPLE): link(img, f"{TILES}/labels/{t}.txt", out, f"v_{t}_r{k}"); nv += 1
    rnd = random.Random(0); nr = 0
    for ds in REPLAY:
        imgs = sorted(glob.glob(f"{cfg.PRETRAIN_DATASETS}/{ds}/images/train/*"))
        for img in rnd.sample(imgs, N_REPLAY_EACH):
            b = os.path.splitext(os.path.basename(img))[0]
            link(img, f"{cfg.PRETRAIN_DATASETS}/{ds}/labels/train/{b}.txt", out, f"r_{ds}_{b}"); nr += 1
        vimgs = sorted(glob.glob(f"{cfg.PRETRAIN_DATASETS}/{ds}/images/val/*"))
        for img in rnd.sample(vimgs, min(N_VAL_EACH, len(vimgs))):
            b = os.path.splitext(os.path.basename(img))[0]; d = f"{out}/images/val/{ds}_{b}{os.path.splitext(img)[1]}"
            try: os.link(img, d)
            except OSError: shutil.copy(img, d)
            shutil.copy(f"{cfg.PRETRAIN_DATASETS}/{ds}/labels/val/{b}.txt", f"{out}/labels/val/{ds}_{b}.txt")
    open(f"{out}/data.yaml", "w").write(f"path: {out}\ntrain: images/train\nval: images/val\nnames:\n  0: item\n")
    print(f"ft_{name}: {nv} verified tiles ({len(pages)} pages x{OVERSAMPLE}) + {nr} replay")


def train(name, dev):
    from ultralytics import YOLO
    m = YOLO(cfg.SOUP5)
    m.train(data=f"{cfg.WORK}/datasets/ft_{name}/data.yaml", imgsz=1280, epochs=20, batch=4, device=dev, optimizer="SGD", lr0=0.001,
            cos_lr=True, warmup_epochs=1, patience=1000, single_cls=True, mosaic=0.3, close_mosaic=3, scale=0.25, translate=0.1,
            degrees=0, fliplr=0.5, hsv_h=0, hsv_s=0, hsv_v=0.2, workers=8, seed=0, project=f"{cfg.WORK}/runs", name=f"ft_{name}",
            exist_ok=True, verbose=False, plots=False)
    print("FT_DONE", name, flush=True)


def predict(name, dev, which):
    """Inference as for the base detector: page size adaptive between 1280 and 2048, conf 0.10, keep score >= 0.50."""
    from ultralytics import YOLO
    m = YOLO(f"{cfg.WORK}/runs/ft_{name}/weights/last.pt"); res = {}
    for n in pages_of(which):
        p = f"{cfg.IMG}/{n}.png"; W, H = Image.open(p).size; L = max(W, H)
        r = m.predict(p, imgsz=max(1280, min(2048, int(round(1280 * L / 3300 / 32)) * 32)), conf=0.10, iou=0.5, max_det=1500, verbose=False, device=dev)[0]
        res[n] = [[round(float(v), 1) for v in b] + [round(float(c), 4)] for b, c in zip(r.boxes.xyxy.cpu().numpy(), r.boxes.conf.cpu().numpy()) if c >= 0.50]
    json.dump(res, open(f"{OUT}/{name}_{which}.json", "w")); print("FT_PRED", name, which, len(res), flush=True)


if __name__ == "__main__":
    a = sys.argv[1:]
    if a[0] == "tiles": make_tiles()
    elif a[0] == "build": build(a[1], a[2])
    elif a[0] == "train": train(a[1], int(a[2]))
    elif a[0] == "predict": predict(a[1], int(a[2]), a[3])
