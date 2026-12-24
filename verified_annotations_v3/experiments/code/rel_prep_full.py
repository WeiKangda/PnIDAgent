"""Re-scorer data in which every test-page input comes from a model trained on all 40 training pages, as the standard
detector baselines do: the large-equipment view from big_A40 (all 40 pages; big_A had 35), the tile view from tile_A
(all 40, as before), and the pipe context from the first-version U-Net trained on all 40 pages (pipe_seg_v1A40; before,
the mean of the two fold models). The training pages keep their out-of-fold inputs (rel_data_pipe), which the re-scorer
is trained on. The soup5 views need no labels and stay as they are.

  python rel_prep_full.py     -> WORK/rel_data_pipe40/<page>.npz   (REL_DATA=rel_data_pipe40)
  python rel_prep_full.py ft  -> WORK/rel_data_ft40/<page>.npz: the five base views from the base detector fine-tuned on
                                 the human boxes (ft_views.py; training pages out of fold) instead of soup5, every page rebuilt
  python rel_prep_full.py fr  -> WORK/rel_data_frs/<page>.npz: the five base views from the Faster R-CNN baseline
                                 (fr_views.py; training pages out of fold) instead of soup5, every page rebuilt
  python rel_prep_full.py yv  -> WORK/rel_data_yvs/<page>.npz: the five base views from the YOLO11x baseline
                                 (VIEW_DET=yolo fr_views.py)
  REL_ONLY=1 (with fr or yv)  -> rel_data_frsF / rel_data_yvsF: only the five views of that one detector (no large-equipment
                                 and tile views; train and predict with REL_NVIEW=5): the single-detector ablation of 20 December
"""
import glob, json, os, shutil, sys
import cfg
import cv2, numpy as np
from multiprocessing import Pool
HERE = os.path.dirname(os.path.abspath(__file__)); sys.path.insert(0, HERE)
from selfsim import SRC, CACHE, sp, gt_of
import rescore_pool as rp
from rescore_pool import build_pool
from structure import segments
from crop_cnn import crop
from rel_prep import one2one
FT = sys.argv[1] if len(sys.argv) > 1 and sys.argv[1] in ("ft", "fr", "yv") else None      # source of the five base views
ONLY = os.environ.get("REL_ONLY") == "1"; TXF = os.environ.get("REL_TXF") == "1"   # REL_TXF=1: text tokens with 4 more features (rel_model.text_feats)
EXTRA = [float(x) for x in os.environ.get("VIEW_EXTRA", "").split(",") if x]   # VIEW_EXTRA=0.5,0.33: more down-scaled views of the same model (large equipment)
SUF = f"_s{os.environ['BASE_SEED']}" if os.environ.get("BASE_SEED", "0") != "0" and FT in ("fr", "yv") else ""   # Faster R-CNN views of another seed
OUT = f"{cfg.WORK}/rel_data_{ {'ft': 'ft40', 'fr': 'frs', 'yv': 'yvs', None: 'pipe40'}[FT] }{'F' if ONLY else ''}{'X' if EXTRA else ''}{'T' if TXF else ''}{SUF}"; os.makedirs(OUT, exist_ok=True)
V5 = {"ft": "ft5", "fr": "fr5", "yv": f"yv{5 + len(EXTRA)}", None: "soup5"}[FT] + SUF
D = json.load(open(f"{CACHE}/{V5}.json")); T = json.load(open(f"{CACHE}/{V5}_tta.json"))
BIGA = json.load(open(f"{CACHE}/big4.json"))
BIG = json.load(open(f"{CACHE}/big_B40.json")); TILE = json.load(open(f"{CACHE}/tile4.json"))


def text_tokens(n):
    from rel_model import text_feats
    return np.array([t["box"] + [sum(ch.isalnum() for ch in t["text"]), sum(ch.isdigit() for ch in t["text"])] + text_feats(t["text"])
                     for t in json.load(open(f"{cfg.OCR_RAW}/{n}.json")) if t["score"] >= 0.5], float).reshape(-1, 10)


def work(n):
    train = n in sp["A_train"]
    if train and not FT:
        shutil.copy(f"{cfg.WORK}/rel_data_pipe/{n}.npz", f"{OUT}/{n}.npz"); return 0
    g = cv2.imread(glob.glob(f"{SRC}/{glob.escape(n)}.*")[0], 0); H, W = g.shape; sc = 3300 / max(H, W)
    B, V = build_pool({"base": D[n], **T[n]} if ONLY else {"base": D[n], **T[n], "big4": BIGA[n] if train else BIG[n], "tile4": TILE[n]})
    G = np.array(gt_of(n, W, H), float).reshape(-1, 4)
    crops = np.array([(crop(g, b)[0] * 255).astype(np.uint8) for b in B]) if len(B) else np.zeros((0, 64, 64), np.uint8)
    y, tgt, has = one2one(B, G)
    if train:                                          # out-of-fold pipe tokens and labels, as rel_data_pipe
        z = np.load(f"{cfg.WORK}/rel_data_pipe/{n}.npz")
        np.savez_compressed(f"{OUT}/{n}.npz", B=np.asarray(B, float).reshape(-1, 4), V=V, crops=crops, y=y, tgt=tgt, has=has, L=z["L"], ly=z["ly"], TX=text_tokens(n) if TXF else z["TX"], G=z["G"], WH=z["WH"])
        return len(B)
    pm = cv2.imread(f"{cfg.WORK}/pipe_seg_v1A40/{n}.png", 0) >= 128
    Hs, Vs, _ = segments(g, sc, ink=pm)
    L = np.concatenate([np.column_stack([Hs[:, 0], Hs[:, 2] - Hs[:, 3] / 2, Hs[:, 1], Hs[:, 2] + Hs[:, 3] / 2, np.zeros(len(Hs))]),
                        np.column_stack([Vs[:, 2] - Vs[:, 3] / 2, Vs[:, 0], Vs[:, 2] + Vs[:, 3] / 2, Vs[:, 1], np.ones(len(Vs))])]) if len(Hs) + len(Vs) else np.zeros((0, 5))
    tx = text_tokens(n) if TXF else [t["box"] + [sum(ch.isalnum() for ch in t["text"]), sum(ch.isdigit() for ch in t["text"])] for t in json.load(open(f"{cfg.OCR_RAW}/{n}.json")) if t["score"] >= 0.5]
    np.savez_compressed(f"{OUT}/{n}.npz", B=np.asarray(B, float).reshape(-1, 4), V=V, crops=crops, y=y, tgt=tgt, has=has, L=L,
                        ly=np.full(len(L), -1, np.float32), TX=np.array(tx, float).reshape(-1, 10 if TXF else 6), G=G, WH=np.array([W, H]))
    return len(B)


if __name__ == "__main__":
    rp.VIEWS[:] = ["base", "s1.25", "s0.8", "flipx", "flipy"] + [f"s{e:g}" for e in EXTRA] + ([] if ONLY else ["big4", "tile4"])
    assert set(BIG) >= set(sp["B_test"])
    with Pool(20) as p: r = p.map(work, sp["A_train"] + sp["B_test"])
    print("test-page candidates:", sum(r))
