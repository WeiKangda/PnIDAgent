"""The whole pipeline: text (PP-OCRv5), pipe lines (U-Net), symbols (7-view candidates + relational re-scorer), graph
(topo.build) and the language-model JSON of the graph.

  python pipeline.py --image page.png --out DIR [--gpu 0]     one page image, every model (entry point, task 5)
  python pipeline.py --image page.png --out DIR --v3            the official third version (21 December 2026), below
  python pipeline.py --test-pages --out DIR                     task 4: the 25 test pages, from the outputs of tasks 1 and 3
  add --v2 for the second version (all its choices made on the training pages; README "Second version"):
    symbols  the re-scorers of every tag in config "rescorer_tags_v2" (5 folds each, mean), selection of
             config "rescorer_selection_v2" (WORK/rel_runs/<name>_eval.json)
    lines    lines2.py on the probability of the U-Net trained with rotated tiles on all 40 training pages
             (WORK/pipe_seg_rot4/unet_A.pt; the re-scorer keeps the pipe context of the first U-Nets it was trained with)
    graph    topo.build with the X-crossing decisions of xcross.py (stricter dot test)
  add --light as well for the light-line correction of contrast.py (added after the test pages were scored; pages
  with light, thin pipe lines are darkened before the U-Net, the line extraction and the graph; symbols unchanged)

--v3 (with --image): light-line correction (contrast.py); symbols: the 7 views (page, x1.25, x0.8, flips, x0.5, x0.33)
of the YOLO11x model on all 40 training pages (WORK/runs/baseline_yolo_40), pooled and re-scored by the re-scorer on all
40 training pages (WORK/rel_runs/v3_yvsX_foldfull.pt; pipe tokens from WORK/pipe_seg_v1A40/unet_A.pt), graph symbols at
score 0.01 / IoU 0.2 / containment 0.8, symbol output at 0.03 / 0.3 / 0.6 (symbol_detection.json); lines: lines2.py at
40 / 48 on the ConvNeXt-Small pipe U-Net (WORK/pipe_seg_cnxsT/unet_A.pt) and branch tracing on the ConvNeXt-Small
junction U-Net (WORK/pipe_seg_jctS/unet_A.pt); graph: topo.build at tol 10 / pad 10 with xcross.py, the graph classifier
WORK/graph_clean/rescorer_yvsX_light_graph2_cnxsT_jctS_bt_c.pkl (threshold 0.25) and the degree-2 merge. Its maps are
written to WORK/_image_maps/. Test pages: results/pipeline_v3_yvsX2 (same models and settings).

Writes per page DIR/<page>/: text.json, lines.json, symbols.json, graph.json, graph_llm.json (formats in
experiments/README.md, task 4). Models and paths come from cfg.py / config.json (keys below); for --image:
  tile and large-equipment detectors on all training pages: WORK/runs/tile_A, WORK/runs/(detect/runs/)big_A
  pipe U-Nets: WORK/pipe_seg/unet_A1.pt, unet_A2.pt (mean of the two)
  re-scorers: WORK/rel_runs/<rescorer_tag>_fold{0..4}.pt and the selection in <rescorer_tag>_eval.json
  classifier for the node categories: config "classifier_weights" (trained on the training pages only)
  OCR: config "ocr_python", a Python with paddleocr (PP-OCRv5); ocr5_pages.py is run in it
"""
import argparse, glob, json, os, shutil, subprocess, sys, tempfile
import cv2, numpy as np
import cfg

# the settings of the final re-scorer; rel_model2.py reads them when it is imported
os.environ.update(REL_STAGEEMB="1", REL_CVCROP="1", REL_CASC="avg_first", REL_DATA="rel_data_pipe")
HERE = os.path.dirname(os.path.abspath(__file__))
V3 = "--v3" in sys.argv and "--image" in sys.argv
if V3:   # the official third version: settings chosen on the training pages (results/pipeline_v3/README.md), read at import
    for _k, _v in {"LINES_THR": "40", "LINES_DTHR": "48", "TOPO_KW": "tol=10,pad=10", "PIPE_COORD": "1", "PIPE_ENC": "cnxs",
                   "GRAPH_CLEAN": f"{cfg.WORK}/graph_clean/rescorer_yvsX_light_graph2_cnxsT_jctS_bt_c.pkl",
                   "LINES_UNET": "_image_maps", "JCT_MAPS": "_image_maps", "BRANCH_TRACE": "_image_maps"}.items():
        os.environ.setdefault(_k, _v)
TOPO = os.path.join(cfg.RELEASE, "topology_verified", "code"); sys.path.insert(0, TOPO)
import topo, build_connectivity as bc                                      # noqa: E402
from structure import segments                                             # noqa: E402
import lines2, xcross, contrast                                            # noqa: E402
C = json.load(open(os.environ.get("PNID_CONFIG", os.path.join(HERE, "config.json"))))
TAG = C.get("rescorer_tag", "v3_prt2cv_se")
TAGS_V2 = C.get("rescorer_tags_v2", [TAG]); SEL_V2 = C.get("rescorer_selection_v2", TAG)
LINES_UNET = os.environ.get("LINES_UNET", "pipe_seg_rot4")   # folder (in WORK) of the U-Net the --v2 lines come from (pipe_seg_r34: PIPE_COORD=1 PIPE_ENC=34)
TOPO_KW = {k: int(v) for k, v in (x.split("=") for x in os.environ.get("TOPO_KW", "").split(",") if x)}   # TOPO_KW="tol=14,pad=8": topo.build snapping tolerances (default 12, 8), chosen on the training pages
GRAPH_CLEAN = os.environ.get("GRAPH_CLEAN")   # model file of graph_clean.py, applied to the graph (third version)
BRANCH_TRACE = os.environ.get("BRANCH_TRACE")   # folder (in WORK) of junction maps: missing branch lines traced by branch_trace.py (third version)
CAPTION_DIST = 100.0          # a text line is a caption of the nearest symbol within this distance (px), as digitize_pnid.py


# ---------------- text ----------------
def text_items(raw):
    return [{"id": i, "box": [round(float(v), 1) for v in r["box"]], "text": r["text"], "rot": r.get("rot", "0"), "score": round(float(r["score"]), 4)}
            for i, r in enumerate(raw)]


def run_ocr(image, name):
    """PP-OCRv5 as in task 3 (ocr5_pages.py), in the Python that has paddleocr."""
    tmp = tempfile.mkdtemp(); shutil.copy(image, f"{tmp}/{name}.png"); out = tempfile.mkdtemp()
    stale = f"{cfg.WORK}/ocr_cand/{name}.json"                 # ocr5_pages.py skips a page it has read before
    if os.path.exists(stale): os.remove(stale)
    env = dict(os.environ, IMG_DIR=tmp, PNID_CONFIG=_write_cfg({"ocr_raw": out}))
    subprocess.run([C.get("ocr_python", sys.executable), os.path.join(HERE, "ocr5_pages.py"), "0", "1", C.get("ocr_device", "gpu:0")], env=env, check=True)
    return json.load(open(f"{out}/{name}.json"))


def _write_cfg(over):
    d = dict(C); d.update(over)
    for k in ("release", "work", "soup5_weights", "crop_encoder_weights", "pretrain_datasets"):
        if k in d and not os.path.isabs(d[k]): d[k] = os.path.normpath(os.path.join(HERE, d[k]))
    f = tempfile.mktemp(suffix=".json"); json.dump(d, open(f, "w")); return f


# ---------------- lines ----------------
def pipe_lines(g, prob):
    """Horizontal and vertical pipe segments on the ink that the U-Net calls pipe (probability >= 0.5)."""
    Hs, Vs, _ = segments(g, 3300 / max(g.shape), ink=prob >= 128)
    segs = [[float(a), float(y), float(b), float(y)] for a, b, y, _ in Hs] + [[float(x), float(a), float(x), float(b)] for a, b, x, _ in Vs]
    return [[round(v, 1) for v in s] for s in segs]


def unet_prob(g, dev, weights=("pipe_seg/unet_A1.pt", "pipe_seg/unet_A2.pt")):
    import torch, pipe_seg as ps
    probs = []
    for k in weights:
        m = ps.UNet().to(dev); m.load_state_dict(torch.load(f"{cfg.WORK}/{k}", map_location=dev)); m.eval()
        probs.append(ps.infer(m, g, dev))
    p = np.mean(probs, 0); ink = g < 160
    return (np.clip(p, 0, 1) * 255 * ink).astype(np.uint8)


# ---------------- symbols ----------------
def symbol_boxes(image, g, text_raw, prob, dev, tags=(TAG,), sel=TAG):
    """Candidates from the 7 views, re-scored by the 5 fold re-scorers (mean), selected as chosen on the training pages."""
    import torch
    from ultralytics import YOLO
    import rescore_pool as rp, tile_predict as tp, rel_model as V1, rel_model2 as M2
    from crop_cnn import crop
    from selfsim import adaptive
    im = cv2.imread(image); H, W = im.shape[:2]; base = adaptive(max(W, H)); views = {}
    m = YOLO(cfg.SOUP5)
    for tag, s, fl in (("base", 1.0, None), ("s1.25", 1.25, None), ("s0.8", 0.8, None), ("flipx", 1.0, 1), ("flipy", 1.0, 0)):
        x = cv2.flip(im, fl) if fl is not None else im
        r = m.predict(x, imgsz=base if tag == "base" else int(round(base * s / 32)) * 32, conf=0.05, iou=0.5, max_det=2000, verbose=False, device=dev)[0]
        bx = r.boxes.xyxy.cpu().numpy()
        if fl == 1: bx[:, [0, 2]] = W - bx[:, [2, 0]]
        if fl == 0: bx[:, [1, 3]] = H - bx[:, [3, 1]]
        views[tag] = [b.tolist() + [float(c)] for b, c in zip(bx, r.boxes.conf.cpu().numpy())]
    views["tile4"] = tp.predict_page(YOLO(f"{cfg.WORK}/runs/tile_A/weights/last.pt"), image, dev)
    bw = (glob.glob(f"{cfg.WORK}/runs/big_A/weights/last.pt") + glob.glob(f"{cfg.WORK}/runs/detect/runs/big_A/weights/last.pt"))[0]
    r = YOLO(bw).predict(image, imgsz=1280, conf=0.1, iou=0.5, verbose=False, device=dev)[0]
    views["big4"] = [b.tolist() + [float(c)] for b, c in zip(r.boxes.xyxy.cpu().numpy(), r.boxes.conf.cpu().numpy())]
    if "big4" not in rp.VIEWS: rp.VIEWS.extend(["big4", "tile4"])
    B, V = rp.build_pool(views)
    crops = np.array([(crop(g, b)[0] * 255).astype(np.uint8) for b in B]) if len(B) else np.zeros((0, 64, 64), np.uint8)
    Hs, Vs, _ = segments(g, 3300 / max(H, W), ink=prob >= 128)
    L = np.concatenate([np.column_stack([Hs[:, 0], Hs[:, 2] - Hs[:, 3] / 2, Hs[:, 1], Hs[:, 2] + Hs[:, 3] / 2, np.zeros(len(Hs))]),
                        np.column_stack([Vs[:, 2] - Vs[:, 3] / 2, Vs[:, 0], Vs[:, 2] + Vs[:, 3] / 2, Vs[:, 1], np.ones(len(Vs))])]) if len(Hs) + len(Vs) else np.zeros((0, 5))
    TX = np.array([t["box"] + [sum(ch.isalnum() for ch in t["text"]), sum(ch.isdigit() for ch in t["text"])] for t in text_raw if t["score"] >= 0.5], float).reshape(-1, 6)
    nB = len(B)
    z = {"B": np.asarray(B, float).reshape(-1, 4), "V": V, "crops": crops, "y": np.zeros(nB, np.float32), "tgt": np.zeros((nB, 4), np.float32),
         "has": np.zeros(nB, np.float32), "L": L, "ly": np.full(len(L), -1, np.float32), "TX": TX, "G": np.zeros((0, 4)), "WH": np.array([W, H])}
    outs = []
    for tag in tags:
        for k in range(5):
            model = M2.PRT2().to(dev); model.load_state_dict(torch.load(f"{cfg.WORK}/rel_runs/{tag}_fold{k}.pt", map_location=dev))
            outs.append(M2.predict(model, z, g, dev, 2))
    p, b = np.mean([o[0] for o in outs], 0), np.mean([o[1] for o in outs], 0)
    t, nt, ct = json.load(open(f"{cfg.WORK}/rel_runs/{sel}_eval.json"))["cfg"]
    idx = np.where(p >= t)[0]; keep = rp.nms([list(b[i]) for i in idx], p[idx], nt, ct)
    return [[round(float(v), 1) for v in b[idx[i]]] + [round(float(p[idx[i]]), 4)] for i in sorted(keep, key=lambda i: -p[idx[i]])]


V3_VIEWS = (("base", 1.0, None), ("s1.25", 1.25, None), ("s0.8", 0.8, None), ("flipx", 1.0, 1), ("flipy", 1.0, 0), ("s0.5", 0.5, None), ("s0.33", 0.33, None))


def symbols_v3(im, g, text_raw, pm, dev, gpu, light):
    """Third version: candidates from the 7 views of one YOLO11x model, re-scored by v3_yvsX (as fr_views.py,
    rel_prep_full.py yv, rel_model2.py and frs_light.py with VIEW_EXTRA=0.5,0.33). im: BGR page, g: gray page (the
    darkened one on a light-line page), pm: pipe mask of the first-version U-Net. -> (graph symbols, symbol output)."""
    import torch
    from ultralytics import YOLO
    import rescore_pool as rp, tile_predict as tp, rel_model2 as M2
    from crop_cnn import crop
    H, W = g.shape; m = YOLO(f"{cfg.WORK}/runs/baseline_yolo_40/weights/last.pt"); views = {}
    for tag, s, fl in V3_VIEWS:
        x = cv2.flip(im, fl) if fl is not None else im
        if s != 1.0: x = cv2.resize(x, (round(W * s), round(H * s)), interpolation=cv2.INTER_AREA if s < 1 else cv2.INTER_LINEAR)
        bx = np.asarray(tp.predict_page(m, x, int(gpu) if str(gpu).isdigit() else gpu), float).reshape(-1, 5); bx[:, :4] /= s
        if fl == 1: bx[:, [0, 2]] = W - bx[:, [2, 0]]
        if fl == 0: bx[:, [1, 3]] = H - bx[:, [3, 1]]
        views[tag] = bx.tolist() if light else [[round(float(v), 2) for v in b] for b in bx]      # frs_light.py / fr_views.py
    rp.VIEWS[:] = [t for t, _, _ in V3_VIEWS]
    B, V = rp.build_pool(views)
    crops = np.array([(crop(g, b)[0] * 255).astype(np.uint8) for b in B]) if len(B) else np.zeros((0, 64, 64), np.uint8)
    Hs, Vs, _ = segments(g, 3300 / max(H, W), ink=pm)
    L = np.concatenate([np.column_stack([Hs[:, 0], Hs[:, 2] - Hs[:, 3] / 2, Hs[:, 1], Hs[:, 2] + Hs[:, 3] / 2, np.zeros(len(Hs))]),
                        np.column_stack([Vs[:, 2] - Vs[:, 3] / 2, Vs[:, 0], Vs[:, 2] + Vs[:, 3] / 2, Vs[:, 1], np.ones(len(Vs))])]) if len(Hs) + len(Vs) else np.zeros((0, 5))
    TX = np.array([t["box"] + [sum(ch.isalnum() for ch in t["text"]), sum(ch.isdigit() for ch in t["text"])] for t in text_raw if t["score"] >= 0.5], float).reshape(-1, 6)
    nB = len(B)
    z = {"B": np.asarray(B, float).reshape(-1, 4), "V": V, "crops": crops, "y": np.zeros(nB, np.float32), "tgt": np.zeros((nB, 4), np.float32),
         "has": np.zeros(nB, np.float32), "L": L, "ly": np.full(len(L), -1, np.float32), "TX": TX, "G": np.zeros((0, 4)), "WH": np.array([W, H])}
    model = M2.PRT2(use_det=False, nview=len(V3_VIEWS), use_line=True, use_text=True).to(dev)
    model.load_state_dict(torch.load(f"{cfg.WORK}/rel_runs/v3_yvsX_foldfull.pt", map_location=dev))
    s, rb = M2.predict(model, z, g, dev, 2); rb = np.asarray(rb, float).reshape(-1, 4); s = np.asarray(s, float)
    sc = {tuple(np.round(b, 3)): float(v) for b, v in zip(rb, s)}
    graph_syms = [[round(float(v), 1) for v in b] + [round(sc[tuple(np.round(b, 3))], 4)] for b in rp.select([list(b) for b in rb], s, 0.01, 0.2, 0.8)]
    idx = np.where(s >= 0.03)[0]; k = rp.nms([list(rb[i]) for i in idx], s[idx], 0.3, 0.6)
    out = [[round(float(v), 1) for v in rb[idx[i]]] + [round(float(s[idx[i]]), 4)] for i in sorted(k, key=lambda i: -s[idx[i]])]
    return graph_syms, out


def maps_v3(image, g, gl, k, name, dev, gpu):
    """The U-Net maps of the third version for one page: pipe probability (ConvNeXt-Small) of the page for the graph
    classifier and of the darkened page for the lines, the junction maps, and the first-version pipe mask for the
    re-scorer's pipe tokens. The page maps go to WORK/_image_maps/ where graph_clean.py and branch tracing read them."""
    D = f"{cfg.WORK}/_image_maps"; os.makedirs(D, exist_ok=True); tmp = tempfile.mkdtemp()
    p_page = unet_prob(g, dev, ("pipe_seg_cnxsT/unet_A.pt",)); cv2.imwrite(f"{D}/{name}.png", p_page)
    p_lines = p_page if k is None else unet_prob(gl, dev, ("pipe_seg_cnxsT/unet_A.pt",))
    env = dict(os.environ, PIPE_JCT="1"); cv2.imwrite(f"{tmp}/g.png", g)
    subprocess.run([sys.executable, os.path.join(HERE, "unet_map.py"), f"{tmp}/g.png", "pipe_seg_jctS/unet_A.pt", f"{tmp}/j.png", str(gpu)], env=env, check=True)
    shutil.copy(f"{tmp}/j_jct.png", f"{D}/{name}_jct.png")
    g1 = g if k is None else np.round(gl).astype(np.uint8); cv2.imwrite(f"{tmp}/g1.png", g1)
    env1 = {e: v for e, v in os.environ.items() if not e.startswith("PIPE_")}
    subprocess.run([sys.executable, os.path.join(HERE, "unet_map.py"), f"{tmp}/g1.png", "pipe_seg_v1A40/unet_A.pt", f"{tmp}/v1.png", str(gpu)], env=env1, check=True)
    return p_lines, cv2.imread(f"{D}/{name}_jct.png"), cv2.imread(f"{tmp}/v1.png", 0) >= 128, g1


# ---------------- graph ----------------
def graph(g, name, syms, segs, v2=False):
    """topo.build on the predicted symbols and lines (no manual edits), in the format of topology_verified/<page>.json.
    v2: the X crossings decided by xcross.py."""
    H, W = g.shape
    S = [(tuple(int(round(v)) for v in s), "solid") for s in segs]; sy = [(i, tuple(int(round(v)) for v in s[:4])) for i, s in enumerate(syms)]
    nodes, edges, crossings, _, _, paths = topo.build(S, sy, g, **TOPO_KW, decisions=xcross.decisions(S, sy, g, jmap=xcross.jmap_of(name, g.shape), **TOPO_KW) if v2 else None)
    if GRAPH_CLEAN:                       # graph_clean.py: drop the dangling edges its model rejects
        import graph_clean, pickle
        Mc = pickle.load(open(GRAPH_CLEAN, "rb")); d2 = graph_clean.degree2(edges)
        bad = graph_clean.rejected(name, nodes, edges, sy, g, Mc, {i: s[4] for i, s in enumerate(syms)})
        edges = [e for i, e in enumerate(edges) if i not in bad]; paths = [q for i, q in enumerate(paths) if i not in bad]
        if Mc.get("contract"): nodes, edges, paths = graph_clean.contract(nodes, edges, paths, only=d2)
    used = {x for ed in edges for x in (ed[0], ed[1])}; jid = {}
    for k in nodes:
        if k[0] == "jct" and k in used: jid[k] = f"J{len(jid)}"
    nid = lambda k: k[1] if k[0] == "sym" else jid[k]
    symbols = [{"id": i, "bbox": list(b), "score": syms[i][4]} for i, b in sy]
    links = [{"source": nid(u), "target": nid(v), "path": [[round(c, 1) for c in p] for p in path]} for (u, v, _), path in zip(edges, paths)]
    return {"name": name, "width": W, "height": H, "symbols": symbols, "junctions": [{"id": jid[k], "xy": list(nodes[k])} for k in jid],
            "links": links, "neighbors": bc.neighbors(symbols, links),
            "crossings": [{"x": round(c[0], 1), "y": round(c[1], 1), "connected": bool(c[2])} for c in crossings]}


def graph_llm(G, text, classes):
    """Nodes (id, category, captions) and links as symbol pairs: the graph a language model reads."""
    boxes = {s["id"]: s["bbox"] for s in G["symbols"]}; cap = {i: [] for i in boxes}
    for t in text:
        if not t["text"].strip(): continue
        tb = t["box"]; best = None
        for i, b in boxes.items():
            cx, cy = (b[0] + b[2]) / 2, (b[1] + b[3]) / 2
            dx = max(tb[0] - cx, 0, cx - tb[2]); dy = max(tb[1] - cy, 0, cy - tb[3]); d = (dx * dx + dy * dy) ** 0.5
            if best is None or d < best[0]: best = (d, i)
        if best and best[0] <= CAPTION_DIST: cap[best[1]].append((best[0], t["text"].strip()))
    nodes = [{"id": i, "category": classes.get(i, "unknown"), "captions": [x for _, x in sorted(cap[i])]} for i in sorted(boxes)]
    links = sorted({tuple(sorted((int(a), int(b)))) for a, lst in G["neighbors"].items() for b in lst if int(a) != int(b)})
    return {"nodes": nodes, "links": [list(p) for p in links]}


def categories(image, syms, text):
    w = C.get("classifier_weights")
    if not w or not os.path.exists(os.path.join(HERE, w) if not os.path.isabs(w) else w): return {}
    sys.path.insert(0, os.path.join(cfg.RELEASE, "..", "symbol_classifier"))
    from predict import classify
    res = classify(image, [{"id": i, "bbox": s[:4]} for i, s in enumerate(syms)], [{"box": t["box"], "text": t["text"]} for t in text],
                   w if os.path.isabs(w) else os.path.join(HERE, w))
    return {s["id"]: s["category"] for s in res["symbols"]}


def write(out, name, text, segs, syms, G, llm):
    d = os.path.join(out, name); os.makedirs(d, exist_ok=True)
    json.dump({"name": name, "items": text}, open(f"{d}/text.json", "w"))
    json.dump({"solid": segs, "dashed": []}, open(f"{d}/lines.json", "w"))
    json.dump(syms, open(f"{d}/symbols.json", "w")); json.dump(G, open(f"{d}/graph.json", "w")); json.dump(llm, open(f"{d}/graph_llm.json", "w"), indent=1)


def main():
    ap = argparse.ArgumentParser(); ap.add_argument("--image"); ap.add_argument("--test-pages", action="store_true")
    ap.add_argument("--out", required=True); ap.add_argument("--gpu", default="0"); ap.add_argument("--v2", action="store_true"); ap.add_argument("--light", action="store_true"); ap.add_argument("--v3", action="store_true")
    ap.add_argument("--symbols", help="--test-pages: another symbol prediction file (e.g. a baseline detector), used for the lines' pruning and the graph"); a = ap.parse_args()
    if a.test_pages:
        sp = json.load(open(cfg.SPLIT)); R = os.path.join(cfg.RELEASE, "experiments", "results")
        pred = json.load(open(a.symbols or f"{R}/symbol_detection/test_predictions_rescorer{'_v2' if a.v2 else ''}.json"))["pages"]
        for n in sp["B_test"]:
            g = cv2.imread(f"{cfg.IMG}/{n}.png", 0); text = json.load(open(f"{R}/text_ocr/text/{n}.json"))["items"]; syms = pred[n[7:]]
            k = None
            if a.v2 and a.light: g, k = contrast.normalize(g)
            if k is not None: segs = [[round(v, 1) for v in s] for s in lines2.pipe_lines(g, unet_prob(g, f"cuda:{a.gpu}", (f"{LINES_UNET}/unet_A.pt",)), syms)]
            elif a.v2: segs = [[round(v, 1) for v in s] for s in lines2.pipe_lines(g, cv2.imread(f"{cfg.WORK}/{LINES_UNET}/{n}.png", 0), syms)]
            else: segs = pipe_lines(g, cv2.imread(f"{cfg.WORK}/pipe_seg/{n}.png", 0))
            if a.v2 and BRANCH_TRACE:
                import branch_trace
                segs = branch_trace.repair(segs, [b[:4] for b in syms], cv2.imread(f"{cfg.WORK}/{BRANCH_TRACE}/{n}_jct.png"), g, tau=float(os.environ.get("BT_TAU", branch_trace.TAU)), minlen=float(os.environ.get("BT_MINLEN", branch_trace.MINLEN)))[0]   # BT_TAU / BT_MINLEN chosen on the training pages
            if k is not None: print(n, "light-line page, k =", k, flush=True)
            G = graph(g, n, syms, segs, a.v2); llm = graph_llm(G, text, categories(f"{cfg.IMG}/{n}.png", syms, text))
            write(a.out, n, text, segs, syms, G, llm); print(n, len(text), "text,", len(segs), "lines,", len(syms), "symbols,", len(G["links"]), "links", flush=True)
        return
    name = os.path.splitext(os.path.basename(a.image))[0]; dev = f"cuda:{a.gpu}" if a.gpu.isdigit() else a.gpu
    g = cv2.imread(a.image, 0); raw = run_ocr(a.image, name); text = text_items(raw)
    if a.v3:
        import branch_trace
        gl, k = contrast.normalize(g)
        p_lines, J, pm, g1 = maps_v3(a.image, g, gl, k, name, dev, a.gpu)
        im = cv2.imread(a.image) if k is None else cv2.cvtColor(g1, cv2.COLOR_GRAY2BGR)
        syms, det = symbols_v3(im, g1, raw, pm, dev, a.gpu, k is not None)
        segs = [[round(v, 1) for v in s] for s in lines2.pipe_lines(gl, p_lines, syms)]
        segs = branch_trace.repair(segs, [b[:4] for b in syms], J, gl, tau=float(os.environ.get("BT_TAU", branch_trace.TAU)), minlen=float(os.environ.get("BT_MINLEN", branch_trace.MINLEN)))[0]
        G = graph(gl, name, syms, segs, True); cats = categories(a.image, syms, text); llm = graph_llm(G, text, cats)
        write(a.out, name, text, segs, syms, G, llm)
        json.dump({"symbols": det, "selection": "score >= 0.03, duplicate IoU 0.3, containment 0.6"}, open(os.path.join(a.out, name, "symbol_detection.json"), "w"))
        print(name, "light-line page" if k is not None else "", len(text), "text,", len(segs), "lines,", len(syms), "graph symbols,", len(det), "output symbols,", len(G["links"]), "links"); return
    prob = unet_prob(g, dev)
    if a.v2 and a.light: gl, k = contrast.normalize(g)
    else: gl, k = g, None
    if a.v2:
        syms = symbol_boxes(a.image, g, raw, prob, dev, TAGS_V2, SEL_V2)
        segs = [[round(v, 1) for v in s] for s in lines2.pipe_lines(gl, unet_prob(gl, dev, (f"{LINES_UNET}/unet_A.pt",)), syms)]
    else: segs = pipe_lines(g, prob); syms = symbol_boxes(a.image, g, raw, prob, dev)
    G = graph(gl, name, syms, segs, a.v2); llm = graph_llm(G, text, categories(a.image, syms, text))
    write(a.out, name, text, segs, syms, G, llm); print(name, len(text), "text,", len(segs), "lines,", len(syms), "symbols,", len(G["links"]), "links")


if __name__ == "__main__":
    main()
