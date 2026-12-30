"""The symbol classifier out of fold on the 40 training pages (the 4 detector folds by document); the numbers its variants
were compared on (30 December 2026). Reference boxes: class accuracy, macro-F1, actuator accuracy, fault-tree type
accuracy, accuracy on the boxes whose class has fewer than 5 boxes in the other folds; the out-of-fold boxes of the
symbol detector with the PP-OCRv5 text: class F1 and fault-tree type F1 of eval/score.py symbols --classes --pages train.

  python classifier_cv.py NAME CACHE [seed]         # CACHE from classifier_cache.py (or symbol_classifier/build_cache.py)
  env: CLS_ARCH, CLS_EPOCHS, CLS_DETAUG=1 (detector boxes in training), CLS_LEGREP, CLS_WPOW, CLS_LA, CLS_DET=0 (no detector-box scoring)
  -> WORK/classifier_cv/NAME_s<seed>.npz, NAME_s<seed>_det.json, all.jsonl
"""
import json, os, sys, numpy as np, torch
import cfg
sys.path.insert(0, os.path.join(cfg.RELEASE, "..", "symbol_classifier"))
import train_cnn as T
from common import load_cache, ft_type, ft_types
from model import predict_tta
from sklearn.metrics import f1_score
OUTD = f"{cfg.WORK}/classifier_cv"; os.makedirs(OUTD, exist_ok=True)
name, CACHE = sys.argv[1], sys.argv[2]; seed = int(sys.argv[3]) if len(sys.argv) > 3 else 0; epochs = int(os.environ.get("CLS_EPOCHS", T.EPOCHS))
d, meta = load_cache(CACHE); legend = dict(np.load(os.path.join(CACHE, "legend.npz")))
pages = np.array([p if p.startswith("pseudo_") else "pseudo_" + p for p in d["page"].astype(str)]); F4 = json.load(open(cfg.FOLDS_DET)); A = set(json.load(open(cfg.SPLIT))["A_train"])
n_cls, n_act = len(meta["classes"]), len(meta["actuators"]); boxes = T.tensors(d, meta); extra = T.tensors(d, meta, legend)
LEGREP = int(os.environ.get("CLS_LEGREP", "1"))       # each legend symbol repeated LEGREP times in the training set
extra = T.cat(*([extra] * LEGREP))
act_classes, _ = T.head_classes(d, meta)
# downstream check: the out-of-fold boxes of the symbol detector on the training pages, with the PP-OCRv5 text, scored
# by score.py symbols --classes --pages train (class F1 and fault-tree type F1, as on the test pages)
import common, cv2 as _cv2, subprocess
DET = os.environ.get("CLS_DET", "1") == "1"; S = d["crops"].shape[1]; RES = os.path.join(cfg.RELEASE, "experiments", "results")
OOF = json.load(open(f"{RES}/symbol_detection/oof_predictions_rescorer_yvsX_light.json"))["pages"]; DOUT = {}
act_names = [meta["classes"][c] for c in T.head_classes(d, meta)[0]]
def det_classify(net, pg):
    for full in pg:
        n = full[len("pseudo_"):] if full.startswith("pseudo_") else full; bx = OOF.get(n, OOF.get(full, []))
        if not bx: DOUT[n] = []; continue
        g = _cv2.imread(f"{cfg.IMG}/{full}.png", _cv2.IMREAD_GRAYSCALE)
        ink = torch.from_numpy(255 - np.stack([common.crop(g, b[:4], side=S) for b in bx])).float().div(255).unsqueeze(1)
        text = [{"box": t["box"], "text": t["text"]} for t in json.load(open(f"{RES}/text_ocr/text/{full}.json"))["items"]]
        ctx = common.context_features([{"bbox": b[:4], "box_id": i} for i, b in enumerate(bx)], text)
        pc, pa, _ = predict_tta(net, ink, torch.from_numpy(ctx)); dash = meta["actuators"].index("-")
        out = []
        for i, b in enumerate(bx):
            c = meta["classes"][int(pc[i].argmax())]; a = pa[i].copy(); a[dash] = -1
            out.append(list(b[:5]) + [c, meta["actuators"][int(a.argmax())] if c in act_names else "-"])
        DOUT[n] = out
tr_all = np.array([p in A for p in pages])
# CLS_DETAUG=1: the out-of-fold detector boxes of the training pages that match a reference box (IoU >= 0.5) are added
# to the training set with the labels of that box (crops and context as the classifier sees them on the test pages)
DETAUG = os.environ.get("CLS_DETAUG", "0") == "1"
if DETAUG:
    rows = common.load_dataset(); dash = meta["actuators"].index("-"); da = {k: [] for k in ("ink", "ctx", "cls", "act", "pos", "page")}
    def iou(a, b):
        ix = max(0, min(a[2], b[2]) - max(a[0], b[0])); iy = max(0, min(a[3], b[3]) - max(a[1], b[1])); i = ix * iy
        return i / ((a[2] - a[0]) * (a[3] - a[1]) + (b[2] - b[0]) * (b[3] - b[1]) - i + 1e-9)
    for full in sorted(set(pages[tr_all])):
        n = full[len("pseudo_"):]; bx = sorted(OOF.get(n, []), key=lambda b: -b[4]); idx = np.where(pages == full)[0]
        if not bx: continue
        g = _cv2.imread(f"{cfg.IMG}/{full}.png", _cv2.IMREAD_GRAYSCALE); used = set(); keep = []
        for b in bx:
            best, bj = 0.5, None
            for j in idx:
                if j in used: continue
                v = iou(b[:4], rows[j]["bbox"])
                if v >= best: best, bj = v, j
            if bj is not None: used.add(bj); keep.append((b, bj))
        text = [{"box": t["box"], "text": t["text"]} for t in json.load(open(f"{RES}/text_ocr/text/{full}.json"))["items"]]
        ctx = common.context_features([{"bbox": b[:4], "box_id": i} for i, b in enumerate(bx)], text)
        pos_of = {id(b): i for i, b in enumerate(bx)}
        for b, j in keep:
            da["ink"].append(common.crop(g, b[:4], side=S)); da["ctx"].append(ctx[pos_of[id(b)]]); da["cls"].append(d["cls"][j])
            da["act"].append(-1 if d["act"][j] == dash else d["act"][j]); da["pos"].append(d["pos"][j]); da["page"].append(full)
    DA = [torch.from_numpy(255 - np.stack(da["ink"])).float().div(255).unsqueeze(1), torch.from_numpy(np.stack(da["ctx"])),
          np.array(da["cls"]), np.array(da["act"]), np.array(da["pos"])]; DA_page = np.array(da["page"])
    print(f"detector boxes added: {len(DA_page)}", flush=True)
PC = np.zeros((len(pages), n_cls), np.float32); PA = np.zeros((len(pages), n_act), np.float32)
for fi, (f, pg) in enumerate(sorted(F4.items())):
    te = np.where(np.isin(pages, pg))[0]; tr = np.where(tr_all & ~np.isin(pages, pg))[0]
    parts = [[x[tr] for x in boxes], extra]
    if DETAUG: m = np.where(~np.isin(DA_page, pg))[0]; parts.append([x[m] for x in DA])
    net = T.train(*T.cat(*parts), n_cls, n_act, epochs, seed=fi + 10 * seed, log=lambda *a, **k: None)
    pc, pa, _ = predict_tta(net, boxes[0][te], boxes[1][te]); PC[te], PA[te] = pc, pa
    if DET: det_classify(net, pg)
    del net; torch.cuda.empty_cache()
ev = np.where(tr_all)[0]; y = d["cls"][ev]; pr = PC[ev].argmax(1); C, Acts = meta["classes"], meta["actuators"]; dash = Acts.index("-")
pa = PA[ev].copy(); pa[:, dash] = -1; pact = np.array([Acts[a] if c in act_classes else "-" for c, a in zip(pr, pa.argmax(1))])
ra = np.array([Acts[a] for a in d["act"][ev]]); table = ft_types()
hasact = ra != "-"; ftp = np.array([ft_type(C[c], a, table) for c, a in zip(pr, pact)]); ftr = d["ft"][ev].astype(str); hasft = ftr != ""
rare = np.zeros(len(pages), bool)
for f, pg in sorted(F4.items()):
    te_ = np.isin(pages, pg); cnt_ = np.bincount(d["cls"][tr_all & ~te_], minlength=n_cls); rare |= te_ & (cnt_[d["cls"]] < 5)
rr = rare[ev]
r = dict(rare_n=int(rr.sum()), rare_acc=float(np.mean(pr[rr] == y[rr])), common_acc=float(np.mean(pr[~rr] == y[~rr])), name=name, cache=CACHE, seed=seed, detaug=DETAUG, legrep=LEGREP, wpow=os.environ.get("CLS_WPOW", "0.25"), la=os.environ.get("CLS_LA", "0"), arch=os.environ.get("CLS_ARCH", "resnet18"), epochs=epochs, n=len(ev),
         cls_acc=float(np.mean(pr == y)), cls_macroF1=float(f1_score(y, pr, average="macro")), act_acc=float(np.mean(pact[hasact] == ra[hasact])),
         both=float(np.mean((pr == y) & (pact == ra))), ft_acc=float(np.mean(ftp[hasft] == ftr[hasft])))
if DET:
    pf = f"{OUTD}/{name}_s{seed}_det.json"
    json.dump({"pages": DOUT}, open(pf, "w")); sf = pf.replace("_det.json", "_detscore.json")
    subprocess.run([sys.executable, f"{RES}/../eval/score.py", "symbols", "--pred", pf, "--classes", "--pages", "train", "--out", sf], capture_output=True)
    sc = json.load(open(sf)); r.update(det_box_F1=sc["mean"]["box"]["F1"], det_class_F1=sc["mean"]["class"]["F1"], det_ft_F1=sc["mean"]["ft_type"]["F1"],
                                       det_class_F1_pooled=sc["totals"]["class"]["F1_pooled"], det_ft_F1_pooled=sc["totals"]["ft_type"]["F1_pooled"])
print(json.dumps(r), flush=True)
os.makedirs(f"{OUTD}", exist_ok=True)
np.savez(f"{OUTD}/{name}_s{seed}.npz", PC=PC, PA=PA)
open(f"{OUTD}/all.jsonl", "a").write(json.dumps(r) + "\n")
