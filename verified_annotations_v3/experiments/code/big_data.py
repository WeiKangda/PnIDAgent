"""Large-equipment data: the A pages without the 5 validation pages A[::8], only the symbol boxes whose longer side is
at least 150 px; written to WORK/datasets/big_A (images hard-linked or copied).  python big_data.py"""
import json, os, shutil
import cv2
import cfg
sp = json.load(open(cfg.SPLIT)); A = sp["A_train"]; VAL = A[::8]; out = f"{cfg.WORK}/datasets/big_A"
for sd, pages in (("train", [n for n in A if n not in VAL]), ("val", VAL)):
    os.makedirs(f"{out}/images/{sd}", exist_ok=True); os.makedirs(f"{out}/labels/{sd}", exist_ok=True)
    for n in pages:
        src = f"{cfg.IMG}/{n}.png"; dst = f"{out}/images/{sd}/{n}.png"; H, W = cv2.imread(src, 0).shape
        if not os.path.exists(dst):
            try: os.link(src, dst)
            except OSError: shutil.copy(src, dst)
        rows = [l.split() for l in open(f"{cfg.LAB}/{n}.txt") if l.strip()]
        keep = [r for r in rows if max(float(r[3]) * W, float(r[4]) * H) >= 150]
        open(f"{out}/labels/{sd}/{n}.txt", "w").write("".join(" ".join(r) + "\n" for r in keep))
open(f"{out}/data.yaml", "w").write(f"path: {out}\ntrain: images/train\nval: images/val\nnames:\n  0: item\n")
print("big_A:", len(A) - len(VAL), "train pages,", len(VAL), "val pages")
