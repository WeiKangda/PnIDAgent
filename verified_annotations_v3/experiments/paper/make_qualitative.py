"""Qualitative crops of the test pages for the paper: symbols (ours, Faster R-CNN, YOLO11x, Qwen3-VL), pipe lines (reference, ours,
Qwen2.5-VL), connectivity (reference, ours, InternVL3.5 given the reference boxes) and text (PP-OCRv5, Qwen3-VL). Green: matched;
red: extra (false positive); dashed orange: missed; blue: reference. The window of each example is chosen by a fixed rule (most
reference objects; for symbols the largest difference to the baselines, in either direction). Writes figures/qualitative/*.jpg
and meta.json.

  python make_qualitative.py
"""
import json, os, sys
import cv2, numpy as np

EXP = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, os.path.join(EXP, "eval")); sys.path.insert(0, os.path.join(EXP, "code"))
import score as S
ds = S.Dataset(os.path.dirname(EXP))
R = os.path.join(EXP, "results"); SD = os.path.join(R, "symbol_detection"); PL = os.path.join(R, "pipeline_v3_yvsX2")
OUT = os.path.join(os.path.dirname(os.path.abspath(__file__)), "figures", "qualitative"); os.makedirs(OUT, exist_ok=True)
GREEN, RED, ORANGE, BLUE, GRAY = (96, 128, 11), (43, 57, 192), (0, 140, 230), (158, 92, 43), (120, 120, 120)
MAXW = 860
meta = {}

SYM = {"ours": S.load_symbol_preds(os.path.join(SD, "test_predictions_rescorer_yvsX_light.json")),
       "frcnn": S.load_symbol_preds(os.path.join(SD, "test_predictions_fasterrcnn_r50fpn_coco_oofsel.json")),
       "yolo": S.load_symbol_preds(os.path.join(SD, "test_predictions_yolo11x_coco_oofsel.json")),
       "qwen3": S.load_symbol_preds(os.path.join(R, "llm/b6/Qwen3-VL-8B-Instruct/pred.json"))}


def page_rgb(n):
    g = ds.gray(n); g = (255 - (255 - g.astype(np.float32)) * 0.55).astype(np.uint8)    # faded drawing
    return cv2.cvtColor(g, cv2.COLOR_GRAY2BGR)


def dashed_rect(im, b, col, t, d=10):
    x0, y0, x1, y1 = map(int, b)
    for (a, c) in (((x0, y0), (x1, y0)), ((x1, y0), (x1, y1)), ((x1, y1), (x0, y1)), ((x0, y1), (x0, y0))):
        dashed_line(im, a, c, col, t, d)


def dashed_line(im, a, c, col, t, d=10):
    L = float(np.hypot(c[0] - a[0], c[1] - a[1]))
    if L < 1: return
    k = int(L // d) + 1
    for i in range(0, k, 2):
        p = (int(a[0] + (c[0] - a[0]) * i / k), int(a[1] + (c[1] - a[1]) * i / k))
        q = (int(a[0] + (c[0] - a[0]) * min(k, i + 1) / k), int(a[1] + (c[1] - a[1]) * min(k, i + 1) / k))
        cv2.line(im, p, q, col, t, cv2.LINE_AA)


def save(im, win, name):
    x0, y0, x1, y1 = win; c = im[y0:y1, x0:x1]
    if c.shape[1] > MAXW: c = cv2.resize(c, (MAXW, int(c.shape[0] * MAXW / c.shape[1])), interpolation=cv2.INTER_AREA)
    cv2.imwrite(os.path.join(OUT, name), c, [cv2.IMWRITE_JPEG_QUALITY, 80])


def inside(b, w):
    cx, cy = (b[0] + b[2]) / 2, (b[1] + b[3]) / 2
    return w[0] <= cx < w[2] and w[1] <= cy < w[3]


def windows(H, W, ww, wh, step=120):
    for y in range(0, max(1, H - wh + 1), step):
        for x in range(0, max(1, W - ww + 1), step):
            yield (x, y, x + ww, y + wh)


# ------------------------------------------------------------------ symbols
def sym_status(n, key):
    ref = ds.symbol_boxes(n); pr = S.find_page(SYM[key], n) or []
    m = dict(S.match_by_score(pr, ref, 0.5)); got = set(m.values())
    tp = [pr[i]["box"] for i in m]; fp = [p["box"] for i, p in enumerate(pr) if i not in m]
    fn = [ref[j] for j in range(len(ref)) if j not in got]
    return tp, fp, fn, ref


def symbols(n, tag, mode, ww=1100, wh=760):
    st = {k: sym_status(n, k) for k in SYM}; ref = st["ours"][3]
    H, W = ds.gray(n).shape
    def err(k, w): return sum(inside(b, w) for b in st[k][1] + st[k][2])
    best, bw = None, None
    for w in windows(H, W, ww, wh):
        ng = sum(inside(b, w) for b in ref)
        if ng < 8: continue
        if mode == "win": v = (err("frcnn", w) + err("yolo", w)) / 2 - err("ours", w) + 0.02 * ng
        elif mode == "lose": v = err("ours", w) - (err("frcnn", w) + err("yolo", w)) / 2 + 0.02 * ng
        else: v = ng
        if best is None or v > best: best, bw = v, w
    base = page_rgb(n); info = {}
    for k in SYM:
        im = base.copy(); tp, fp, fn, _ = st[k]
        for b in fn: dashed_rect(im, b, ORANGE, 3)
        for b in tp: cv2.rectangle(im, (int(b[0]), int(b[1])), (int(b[2]), int(b[3])), GREEN, 3, cv2.LINE_AA)
        for b in fp: cv2.rectangle(im, (int(b[0]), int(b[1])), (int(b[2]), int(b[3])), RED, 4, cv2.LINE_AA)
        save(im, bw, f"sym_{tag}_{k}.jpg")
        info[k] = {"tp": sum(inside(b, bw) for b in tp), "fp": sum(inside(b, bw) for b in fp), "fn": sum(inside(b, bw) for b in fn)}
    meta[f"sym_{tag}"] = {"page": n, "win": bw, "n_ref": sum(inside(b, bw) for b in ref), "counts": info}


# ------------------------------------------------------------------ lines
def line_status(gt, pred):
    ok = [S._union_frac(p, gt, 8)[0] >= 0.5 for p in pred]
    found = [S._union_frac(g, pred, 8)[0] >= 0.5 for g in gt]
    return ok, found


def seg_in(s, w): return inside((min(s[0], s[2]), min(s[1], s[3]), max(s[0], s[2]), max(s[1], s[3])), w)


def lines(n, tag, ww=1100, wh=760):
    gt = ds.gt_lines(n)
    P = {"ours": S.load_lines(S.find_file(PL, n, "lines.json")),
         "qwen25": S.load_lines(S.find_file(os.path.join(R, "llm/b7/Qwen2.5-VL-7B-Instruct/pages"), n))}
    st = {k: line_status(gt, v) for k, v in P.items()}
    H, W = ds.gray(n).shape; best, bw = None, None
    for w in windows(H, W, ww, wh):
        v = sum(seg_in(s, w) for s in gt)
        if best is None or v > best: best, bw = v, w
    base = page_rgb(n); info = {}
    im = base.copy()
    for s in gt: cv2.line(im, (s[0], s[1]), (s[2], s[3]), BLUE, 4, cv2.LINE_AA)
    save(im, bw, f"line_{tag}_gt.jpg")
    for k, pred in P.items():
        im = base.copy(); ok, found = st[k]
        for s, f in zip(gt, found):
            if not f: dashed_line(im, (s[0], s[1]), (s[2], s[3]), ORANGE, 4)
        for s, o in zip(pred, ok): cv2.line(im, (s[0], s[1]), (s[2], s[3]), GREEN if o else RED, 4 if o else 5, cv2.LINE_AA)
        save(im, bw, f"line_{tag}_{k}.jpg")
        info[k] = {"ok": sum(o for s, o in zip(pred, ok) if seg_in(s, bw)), "bad": sum((not o) for s, o in zip(pred, ok) if seg_in(s, bw)),
                   "miss": sum((not f) for s, f in zip(gt, found) if seg_in(s, bw))}
    meta[f"line_{tag}"] = {"page": n, "win": bw, "n_ref": sum(seg_in(s, bw) for s in gt), "counts": info}


# ------------------------------------------------------------------ connectivity (symbol pairs)
B3 = json.load(open(os.path.join(R, "llm/b3/InternVL3_5-8B-HF/pred.json")))["pages"]


def ctr(b): return (int((b[0] + b[2]) / 2), int((b[1] + b[3]) / 2))


def graph(n, tag, ww=1100, wh=760):
    key = lambda x: ("jct", x) if isinstance(x, str) else ("sym", int(x))
    G0 = json.load(open(os.path.join(ds.tv, n + ".json")))
    gb = {s["id"]: s["bbox"] for s in G0["symbols"]}; gj = {j["id"]: j["xy"] for j in G0["junctions"]}
    g = json.load(open(S.find_file(PL, n, "graph.json")))
    ob = {s["id"]: s["bbox"] for s in g["symbols"]}; oj = {j["id"]: j["xy"] for j in g["junctions"]}
    m = {("sym", p): ("sym", q) for p, q in S.match_iou(ob, gb).items()}; used = set(m.values())
    cand = sorted((float(np.hypot(px - gx, py - gy)), pk, gk) for pk, (px, py) in oj.items() for gk, (gx, gy) in gj.items() if np.hypot(px - gx, py - gy) <= 20)
    for d, pk, gk in cand:
        if ("jct", pk) in m or ("jct", gk) in used: continue
        m[("jct", pk)] = ("jct", gk); used.add(("jct", gk))
    ek = lambda u, v: tuple(sorted([u, v], key=str))
    G = {ek(key(l["source"]), key(l["target"])): l for l in G0["links"]}
    found, ostat = set(), []
    for l in g["links"]:
        u, v = key(l["source"]), key(l["target"]); ok = False
        if u in m and v in m:
            e = ek(m[u], m[v])
            if e in G and e not in found: found.add(e); ok = True
        ostat.append((l, ok))
    def lin(l): return any(inside((min(q[0], q[2]), min(q[1], q[3]), max(q[0], q[2]), max(q[1], q[3])), w_) for q in l["path"])
    H, W = ds.gray(n).shape; best, bw = None, None
    for w_ in windows(H, W, ww, wh):
        v = sum(lin(l) for l in G0["links"])
        if best is None or v > best: best, bw = v, w_
    w_ = bw
    def path(im, l, col, t, dash=False):
        for q in l["path"]:
            a_, c_ = (int(q[0]), int(q[1])), (int(q[2]), int(q[3]))
            if dash: dashed_line(im, a_, c_, col, t)
            else: cv2.line(im, a_, c_, col, t, cv2.LINE_AA)
    base = page_rgb(n); info = {}
    im = base.copy()
    for b in gb.values(): cv2.rectangle(im, (int(b[0]), int(b[1])), (int(b[2]), int(b[3])), BLUE, 2, cv2.LINE_AA)
    for l in G0["links"]: path(im, l, BLUE, 4)
    for xy in gj.values(): cv2.circle(im, (int(xy[0]), int(xy[1])), 7, BLUE, -1, cv2.LINE_AA)
    save(im, bw, f"graph_{tag}_gt.jpg")
    im = base.copy()
    for e, l in G.items():
        if e not in found: path(im, l, ORANGE, 4, True)
    for l, ok in ostat: path(im, l, GREEN if ok else RED, 4 if ok else 5)
    for i, b in ob.items(): cv2.rectangle(im, (int(b[0]), int(b[1])), (int(b[2]), int(b[3])), GREEN if ("sym", i) in m else RED, 2, cv2.LINE_AA)
    for k, xy in oj.items(): cv2.circle(im, (int(xy[0]), int(xy[1])), 7, GREEN if ("jct", k) in m else RED, -1, cv2.LINE_AA)
    save(im, bw, f"graph_{tag}_ours.jpg")
    info["ours"] = {"ok": sum(ok for l, ok in ostat if lin(l)), "bad": sum((not ok) for l, ok in ostat if lin(l)),
                    "miss": sum(1 for e, l in G.items() if e not in found and lin(l))}
    # symbol pairs: ours (own boxes) and the VLM of B3 (reference boxes); only the VLM pairs are drawn
    gpairs = {tuple(sorted((int(a_), int(b_)))) for a_, lst in G0["neighbors"].items() for b_ in lst if int(a_) != int(b_)}
    e3 = S.find_page(B3, n) or {"connections": []}
    vpairs = {tuple(sorted((int(c[0]), int(c[1])))) for c in e3.get("connections", []) if int(c[0]) != int(c[1]) and int(c[0]) in gb and int(c[1]) in gb}
    sm = S.match_iou(ob, gb)
    opairs = {tuple(sorted((int(a_), int(b_)))) for a_, lst in g["neighbors"].items() for b_ in lst if int(a_) != int(b_)}
    omapped = {tuple(sorted((sm[a_], sm[b_]))) for a_, b_ in opairs if a_ in sm and b_ in sm}
    both = lambda p_: inside(gb[p_[0]], bw) and inside(gb[p_[1]], bw)
    im = base.copy()
    for b in gb.values(): cv2.rectangle(im, (int(b[0]), int(b[1])), (int(b[2]), int(b[3])), GRAY, 2, cv2.LINE_AA)
    for p_ in vpairs:
        ok = p_ in gpairs; cv2.line(im, ctr(gb[p_[0]]), ctr(gb[p_[1]]), GREEN if ok else RED, 4 if ok else 5, cv2.LINE_AA)
    save(im, bw, f"graph_{tag}_vlm.jpg")
    gin = {p_ for p_ in gpairs if both(p_)}
    info["pairs"] = {"ref": len(gin), "vlm_ok": len(vpairs & gin), "vlm_bad": sum(1 for p_ in vpairs - gpairs if inside(gb[p_[0]], bw) or inside(gb[p_[1]], bw)),
                     "ours_ok": len(omapped & gin)}
    meta[f"graph_{tag}"] = {"page": n, "win": bw, "n_ref": sum(lin(l) for l in G0["links"]), "counts": info}


# ------------------------------------------------------------------ text
def text(n, tag, ww=1100, wh=760):
    ref = [it for it in json.load(open(ds.path("text", n + ".json")))["items"] if it["text"].strip() != "###"]
    P = {"ocr": json.load(open(S.find_file(PL, n, "text.json"))),
         "qwen3": json.load(open(S.find_file(os.path.join(R, "llm/b8/Qwen3-VL-8B-Instruct/pages"), n)))}
    P = {k: (v["items"] if isinstance(v, dict) else v) for k, v in P.items()}
    H, W = ds.gray(n).shape; best, bw = None, None
    for w in windows(H, W, ww, wh):
        v = sum(inside(it["box"], w) for it in ref)
        if best is None or v > best: best, bw = v, w
    base = page_rgb(n); info = {}
    for k, pred in P.items():
        im = base.copy(); okn = bad = 0
        pn = [(p["box"], S.norm_text(p.get("text"))) for p in pred]
        for p in pred:
            b = p["box"]; cv2.rectangle(im, (int(b[0]), int(b[1])), (int(b[2]), int(b[3])), GRAY, 1, cv2.LINE_AA)
        for it in ref:
            t = S.norm_text(it["text"]); b = it["box"]
            ok = any(pt == t and S.cover(pb, b) >= 0.5 for pb, pt in pn)
            if ok: cv2.rectangle(im, (int(b[0]), int(b[1])), (int(b[2]), int(b[3])), GREEN, 3, cv2.LINE_AA)
            else: dashed_rect(im, b, ORANGE, 3, 8)
            if inside(b, bw): okn += ok; bad += not ok
        save(im, bw, f"text_{tag}_{k}.jpg")
        info[k] = {"ok": okn, "miss": bad}
    meta[f"text_{tag}"] = {"page": n, "win": bw, "n_ref": sum(inside(it["box"], bw) for it in ref), "counts": info}


if __name__ == "__main__" and "--compose" not in sys.argv:
    symbols("pseudo_Power conversion system (NuScale)", "nuscale", "win")
    symbols("pseudo_ESW_APR1400", "esw", "win")
    symbols("pseudo_ECWS_APR1400", "ecws", "lose")
    symbols("pseudo_AC Power_APR1400", "acpower", "dense")
    lines("pseudo_AFW_APR1400", "afw")
    lines("pseudo_RCS-POSRV (APR1400)", "rcs")
    graph("pseudo_AFW (Cristal River)_p1", "cr1")
    graph("pseudo_Instrument Air (APR1400)", "ia")
    text("pseudo_AFW_APR1400", "afw")
    text("pseudo_ECWS_APR1400", "ecws")
    json.dump(meta, open(os.path.join(OUT, "meta.json"), "w"), indent=1, ensure_ascii=False)
    print(json.dumps(meta, ensure_ascii=False))


def compose():
    """Composite figures (figures/fig_qual_*.pdf/png) from the crops, with the counts of each window."""
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    F = os.path.join(os.path.dirname(OUT)); M = json.load(open(os.path.join(OUT, "meta.json")))
    title = lambda k: M[k]["page"][7:].split("_NUREG")[0].split(" Design")[0].replace("_", " ")
    sc = lambda d: f"TP {d['tp']}  FP {d['fp']}  FN {d['fn']}"
    lc = lambda d: f"correct {d['ok']}  wrong {d['bad']}  missed {d['miss']}"
    def grid(rows, name, h=2.0):
        fig, axs = plt.subplots(len(rows), len(rows[0][1]), figsize=(2.3 * len(rows[0][1]), h * len(rows)), squeeze=False)
        for r, (label, panels) in enumerate(rows):
            for c, (img, cap) in enumerate(panels):
                ax = axs[r][c]; ax.imshow(cv2.cvtColor(cv2.imread(os.path.join(OUT, img)), cv2.COLOR_BGR2RGB)); ax.set_xticks([]); ax.set_yticks([])
                ax.set_title(cap, fontsize=6.5, pad=2)
                if c == 0: ax.set_ylabel(label, fontsize=7)
        fig.tight_layout(pad=0.4)
        for ext in ("pdf", "png"): fig.savefig(os.path.join(F, f"{name}.{ext}"), dpi=220, bbox_inches="tight")
        plt.close(fig)
    rows = []
    for k in ("sym_nuscale", "sym_esw", "sym_ecws", "sym_acpower"):
        c = M[k]["counts"]
        rows.append((title(k), [(f"{k}_ours.jpg", "Ours: " + sc(c["ours"])), (f"{k}_frcnn.jpg", "Faster R-CNN: " + sc(c["frcnn"])),
                                (f"{k}_yolo.jpg", "YOLO11x: " + sc(c["yolo"])), (f"{k}_qwen3.jpg", "Qwen3-VL-8B: " + sc(c["qwen3"]))]))
    grid(rows, "fig_qual_symbols")
    rows = [(title(k), [(f"{k}_gt.jpg", f"Reference ({M[k]['n_ref']} segments)"), (f"{k}_ours.jpg", "Ours: " + lc(M[k]["counts"]["ours"])),
                        (f"{k}_qwen25.jpg", "Qwen2.5-VL-7B: " + lc(M[k]["counts"]["qwen25"]))]) for k in ("line_afw", "line_rcs")]
    rows += [(title(k), [(f"{k}_gt.jpg", f"Reference ({M[k]['n_ref']} links)"), (f"{k}_ours.jpg", "Ours, edges: " + lc(M[k]["counts"]["ours"])),
                         (f"{k}_vlm.jpg", f"InternVL3.5 pairs: correct {M[k]['counts']['pairs']['vlm_ok']}  wrong {M[k]['counts']['pairs']['vlm_bad']}")]) for k in ("graph_cr1", "graph_ia")]
    grid(rows, "fig_qual_lines_graph")
    rows = [(title(k), [(f"{k}_ocr.jpg", f"PP-OCRv5: read {M[k]['counts']['ocr']['ok']}  not read {M[k]['counts']['ocr']['miss']}"),
                        (f"{k}_qwen3.jpg", f"Qwen3-VL-8B: read {M[k]['counts']['qwen3']['ok']}  not read {M[k]['counts']['qwen3']['miss']}")]) for k in ("text_afw", "text_ecws")]
    grid(rows, "fig_qual_text", h=2.2)


if __name__ == "__main__" and "--compose" in sys.argv:
    compose()
