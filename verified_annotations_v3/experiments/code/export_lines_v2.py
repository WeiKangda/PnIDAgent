"""Pipe segments of the second version (lines2.py) for a set of pages, from a folder of U-Net probability maps; the
pruning uses the boxes of a symbol prediction file. Used for the training-page (out-of-fold) numbers of the second
version; the test pages come from pipeline.py --test-pages --v2.
  python export_lines_v2.py <maps dir> <symbols.json> <out dir> [train|test]
e.g. python export_lines_v2.py WORK/pipe_seg_rot ../results/symbol_detection/oof_predictions_rescorer_v2.json ../results/pipeline_v2/train_oof/lines train
"""
import json, os, sys
from multiprocessing import Pool
import cv2
import cfg, lines2

maps, symf, out = sys.argv[1:4]; which = sys.argv[4] if len(sys.argv) > 4 else "train"
pages = json.load(open(cfg.SPLIT))["A_train" if which == "train" else "B_test"]; pred = json.load(open(symf))["pages"]
os.makedirs(out, exist_ok=True)


def work(n):
    g = cv2.imread(f"{cfg.IMG}/{n}.png", 0); p = cv2.imread(f"{maps}/{n}.png", 0)
    segs = lines2.pipe_lines(g, p, pred[n[7:] if n.startswith("pseudo_") else n])
    json.dump({"solid": [[round(v, 1) for v in s] for s in segs], "dashed": []}, open(f"{out}/{n}.json", "w"))


if __name__ == "__main__":
    with Pool(16) as P: P.map(work, pages)
    print(len(pages), "pages ->", out)
