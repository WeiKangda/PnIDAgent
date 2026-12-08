"""External pipe-line training data for pretraining the pipe U-Net: the public PID2Graph dataset (Complete pages: OPEN100,
the synthetic Dataset PID and PID2Graph Synthetic). Its graphs give symbol / connector / crossing nodes with boxes and
the solid pipe links between them as straight segments; a link is drawn between the node centres, clipped outside the
boxes of symbol nodes, and kept on the ink (as pipe_seg.target does with gt_lines/). Pages are scaled so that the longer
side is 3300 px, as the pages of this release. None of these pages is one of the 65 pages of this release.
Added on 8 December 2026; reported apart.

  python ext_pipes.py <PID2Graph Complete dir>   -> WORK/ext_pipes/<subset>_<page>.png and <...>_t.png
"""
import glob, os, sys, xml.etree.ElementTree as ET
import cv2, numpy as np
from multiprocessing import Pool
import cfg

NS = "{http://graphml.graphdrawing.org/xmlns}"; OUT = f"{cfg.WORK}/ext_pipes"; POINTS = ("connector", "crossing")


def clip_out(p, q, box):
    """The part of segment p-q outside box (box contains p): move p to where the segment leaves the box."""
    x0, y0, x1, y1 = box; t0 = 0.0
    for t in np.linspace(0, 1, 200):
        x, y = p[0] + (q[0] - p[0]) * t, p[1] + (q[1] - p[1]) * t
        if not (x0 <= x <= x1 and y0 <= y <= y1): t0 = t; break
    else: return None
    return (p[0] + (q[0] - p[0]) * t0, p[1] + (q[1] - p[1]) * t0)


def work(a):
    img, gml, name = a
    r = ET.parse(gml).getroot(); keys = {k.get("id"): k.get("attr.name") for k in r.findall(NS + "key")}; N = {}
    for n in r.iter(NS + "node"):
        d = {keys[x.get("key")]: x.text for x in n.findall(NS + "data")}
        try: N[n.get("id")] = (d.get("label"), [float(d[k]) for k in ("xmin", "ymin", "xmax", "ymax")])
        except (KeyError, TypeError, ValueError): pass
    g = cv2.imread(img, 0)
    if g is None: return 0
    s = 3300 / max(g.shape); g = cv2.resize(g, (round(g.shape[1] * s), round(g.shape[0] * s)), interpolation=cv2.INTER_AREA)
    t = np.zeros_like(g)
    for e in r.iter(NS + "edge"):
        d = {keys[x.get("key")]: x.text for x in e.findall(NS + "data")}
        if d.get("edge_label", "solid") != "solid": continue
        A, B = N.get(e.get("source")), N.get(e.get("target"))
        if A is None or B is None: continue
        pa = ((A[1][0] + A[1][2]) / 2, (A[1][1] + A[1][3]) / 2); pb = ((B[1][0] + B[1][2]) / 2, (B[1][1] + B[1][3]) / 2)
        if A[0] not in POINTS: pa = clip_out(pa, pb, A[1])
        if B[0] not in POINTS and pa is not None: pb = clip_out(pb, pa, B[1])
        if pa is None or pb is None: continue
        cv2.line(t, (int(pa[0] * s), int(pa[1] * s)), (int(pb[0] * s), int(pb[1] * s)), 1, 5)
    t &= (g < 160).astype(np.uint8)
    cv2.imwrite(f"{OUT}/{name}.png", g); cv2.imwrite(f"{OUT}/{name}_t.png", t * 255); return int(t.sum())


if __name__ == "__main__":
    root = sys.argv[1]; os.makedirs(OUT, exist_ok=True); jobs = []
    for sub in ("PID2Graph OPEN100", "Dataset PID", "PID2Graph Synthetic"):
        for gml in sorted(glob.glob(f"{root}/{sub}/*.graphml")):
            stem = gml[:-8]; img = next((stem + x for x in (".png", ".jpg") if os.path.exists(stem + x)), None)
            if img: jobs.append((img, gml, sub.replace(" ", "")[:12] + "_" + os.path.basename(stem)))
    with Pool(16) as p: r = p.map(work, jobs)
    print("pages", len(jobs), "with pipe pixels", sum(1 for v in r if v > 0))
