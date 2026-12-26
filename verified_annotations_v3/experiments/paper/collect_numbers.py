"""Every number of the paper tables and figures, recomputed from the files of this repository with eval/score.py.

Reads the prediction files in ../results/symbol_detection/, the pipeline outputs in ../results/pipeline_v3_*/ (graph.json,
lines.json), the PP-OCRv5 readings in ../results/text_ocr/ and the VLM answers in ../results/llm/, and writes numbers.json
next to this file. No model is run. Two rows (reference symbols with our lines, our symbols with reference lines) rebuild
the graph with eval/score.py graph (topology_verified/code), which needs no trained model either.

  python collect_numbers.py
"""
import json, os, statistics, subprocess, sys

HERE = os.path.dirname(os.path.abspath(__file__)); EXP = os.path.dirname(HERE); REL = os.path.dirname(EXP)
sys.path.insert(0, os.path.join(EXP, "eval"))
import score as S

ds = S.Dataset(REL); R = os.path.join(EXP, "results"); SD = os.path.join(R, "symbol_detection")
TEST, TRAIN = ds.pages("test"), ds.pages("train")
prf = lambda tp, fp, fn: S.prf(tp, fp, fn)


def mean_sd(v):
    v = [x for x in v if x is not None]
    return {"mean": statistics.mean(v), "sd": statistics.stdev(v) if len(v) > 1 else 0.0, "values": v}


# ------------------------------------------------------------------ symbols
def symbols(fname, pages=TEST):
    P = S.load_symbol_preds(os.path.join(SD, fname)); per = []; T = [0, 0, 0]
    for n in pages:
        ref = ds.symbol_boxes(n); pr = S.find_page(P, n) or []; tp = len(S.match_by_score(pr, ref, 0.5))
        c = (tp, len(pr) - tp, len(ref) - tp); per.append(prf(*c)); T = [a + b for a, b in zip(T, c)]
    m = [statistics.mean(x[i] for x in per) for i in range(3)]; p = prf(*T)
    return {"P": p[0], "R": p[1], "F1": p[2], "macro_P": m[0], "macro_R": m[1], "macro_F1": m[2], "tp": T[0], "fp": T[1], "fn": T[2]}


def classes(fname):
    P = S.load_symbol_preds(os.path.join(SD, fname)); ref_cls, ft = ds.classes(); by = {}
    for (c, a), t in ft.items(): by.setdefault(c, set()).add(t)
    ftt = lambda c, a: None if c is None else ft.get((c, a), next(iter(by[c])) if len(by.get(c, ())) == 1 else None)
    out = {}
    for name in ("class", "ft_type"):
        per = []; T = [0, 0, 0]
        for n in TEST:
            ref = ds.symbol_boxes(n); pr = S.find_page(P, n) or []; rc = [ref_cls.get((n, j), (None, None, None)) for j in range(len(ref))]
            ok = (lambda i, j: pr[i]["class"] is not None and pr[i]["class"] == rc[j][0]) if name == "class" else \
                 (lambda i, j: ftt(pr[i]["class"], pr[i]["actuator"]) is not None and ftt(pr[i]["class"], pr[i]["actuator"]) == rc[j][2])
            tp = len(S.match_by_score(pr, ref, 0.5, ok)); c = (tp, len(pr) - tp, len(ref) - tp); per.append(prf(*c)[2]); T = [a + b for a, b in zip(T, c)]
        out[name] = {"F1": prf(*T)[2], "macro_F1": statistics.mean(per)}
    return out


# ------------------------------------------------------------------ lines, graph, text
def lines(d):
    per = []; ng = npd = fg = cp = 0
    for n in TEST:
        gt, ps = ds.gt_lines(n), S.load_lines(S.find_file(d, n, "lines.json"))
        Pp, Rr, F = S.count_scores(gt, ps); per.append((Pp, Rr, F)); ng += len(gt); npd += len(ps); fg += round(Rr * len(gt)); cp += round(Pp * len(ps))
    Pp, Rr = cp / max(1, npd), fg / max(1, ng)
    return {"macro_P": statistics.mean(x[0] for x in per), "macro_R": statistics.mean(x[1] for x in per), "macro_F1": statistics.mean(x[2] for x in per),
            "P": Pp, "R": Rr, "F1": 2 * Pp * Rr / (Pp + Rr) if Pp + Rr else 0.0}


def graph(d):
    """Edge and pair F1 of the pipeline's graph.json files (the scorer of eval/score.py graph on the same graph)."""
    key = lambda x: ("jct", x) if isinstance(x, str) else ("sym", int(x)); E = []; Pp = []; Te = [0, 0, 0]; Tp = [0, 0, 0]; per_page = {}
    for n in TEST:
        G = json.load(open(S.find_file(d, n, "graph.json"))); gn, ge, gb, gp = ds.graph(n)
        boxes = {s["id"]: tuple(s["bbox"]) for s in G["symbols"]}
        nodes = {("sym", s["id"]): None for s in G["symbols"]}; nodes.update({("jct", j["id"]): tuple(j["xy"]) for j in G["junctions"]})
        r = S.graph_score(gn, ge, gb, nodes, [(key(l["source"]), key(l["target"])) for l in G["links"]], boxes, with_counts=True)
        pairs = {tuple(sorted((int(a), int(b)))) for a, lst in G["neighbors"].items() for b in lst if int(a) != int(b)}
        pc = S.pair_counts(pairs, S.match_iou(boxes, gb), gp)
        E.append(r[:3]); Pp.append((pc["P"], pc["R"], pc["F1"])); Te = [a + b for a, b in zip(Te, r[4])]; Tp = [a + b for a, b in zip(Tp, (pc["tp"], pc["fp"], pc["fn"]))]
        per_page[n] = {"edge_F1": r[2], "pair_F1": pc["F1"]}
    mk = lambda L, T: {"macro_P": statistics.mean(x[0] for x in L), "macro_R": statistics.mean(x[1] for x in L), "macro_F1": statistics.mean(x[2] for x in L),
                       "F1": prf(*T)[2], "P": prf(*T)[0], "R": prf(*T)[1]}
    return {"edge": mk(E, Te), "pair": mk(Pp, Tp), "per_page": per_page}


def graph_scored(symbols_arg, lines_arg):
    """eval/score.py graph (topo.build + xcross, light lines), for the rows with reference inputs."""
    out = os.path.join(HERE, "_tmp_graph.json")
    subprocess.run([sys.executable, os.path.join(EXP, "eval", "score.py"), "graph", "--symbols", symbols_arg, "--lines", lines_arg, "--xcross", "--light", "--out", out],
                   check=True, stdout=subprocess.DEVNULL, stderr=subprocess.DEVNULL, env=dict(os.environ, TOPO_KW="tol=10,pad=10"))
    g = json.load(open(out)); os.remove(out); m, t = g["mean"], g["totals"]["pooled"]
    return {"edge": {"macro_F1": m["edge"]["F1"], "F1": t["edge"]["F1"]}, "pair": {"macro_F1": m["pair"]["F1"], "F1": t["pair"]["F1"]}}


def text(d, pages=TEST):
    per = []; read = refs = 0; tp = fp = fn = 0
    for n in pages:
        f = S.find_file(d, n); pred = json.load(open(f)) if f else []
        r = S.text_page(json.load(open(ds.path("text", n + ".json")))["items"], pred["items"] if isinstance(pred, dict) else pred)["all"]
        per.append(r); read += r["read_n"]; refs += r["refs"]; tp += r["tp"]; fp += r["fp"]; fn += r["fn"]
    mm = lambda k: statistics.mean(x[k] for x in per if x[k] is not None)
    return {"det_P": mm("P"), "det_R": mm("R"), "exact": mm("exact"), "cer": mm("cer"), "direction": mm("direction"), "read_rate": mm("read_rate"),
            "read_rate_pooled": read / refs}


def text_given_boxes(d):
    """B4: the model reads the reference text boxes; exact / CER / direction, macro over pages (as eval/score.py text)."""
    per = []
    for n in TEST:
        f = S.find_file(d, n); pred = json.load(open(f))["items"] if f else []
        per.append(S.text_page(json.load(open(ds.path("text", n + ".json")))["items"], pred)["all"])
    mm = lambda k: statistics.mean(x[k] for x in per if x[k] is not None)
    return {"exact": mm("exact"), "cer": mm("cer"), "direction": mm("direction")}


VLMS = ["Qwen3-VL-8B-Instruct", "Qwen2.5-VL-7B-Instruct", "InternVL3_5-8B-HF", "gemma-3-12b-it", "llava-onevision-qwen2-7b-ov-hf", "Llama-3.2-11B-Vision-Instruct"]


def vlm():
    out = {}
    for m in VLMS:
        o = {}
        b6 = json.load(open(f"{R}/llm/b6/{m}/score.json")); o["B6_symbols_F1"] = b6["totals"]["box"]["F1_pooled"]
        b7 = json.load(open(f"{R}/llm/b7/{m}/score.json")); o["B7_lines_F1"] = b7["mean"]["F1"]
        b8 = json.load(open(f"{R}/llm/b8/{m}/score.json")); o["B8_read_rate"] = b8["mean"]["all"]["read_rate"]
        for k in ("zero", "legend"):
            s = json.load(open(f"{R}/llm/b1_{k}/{m}/scores.json")); o[f"B1_class_{k}"] = s["class_accuracy"]; o[f"B1_actuator_{k}"] = s["actuator_accuracy"]
        P = json.load(open(f"{R}/llm/b3/{m}/pred.json")); P = P.get("pages", P); per = []; T = [0, 0, 0]; parsed = 0
        for n in TEST:
            _, _, gb, gp = ds.graph(n); e = S.find_page(P, n) or {"connections": []}
            conns = {tuple(sorted((str(c[0]), str(c[1])))) for c in e.get("connections", []) if str(c[0]) != str(c[1])}
            parsed += bool(e.get("connections"))
            pc = S.pair_counts(conns, {str(i): i for i in gb}, gp); per.append(pc["F1"]); T = [a + b for a, b in zip(T, (pc["tp"], pc["fp"], pc["fn"]))]
        o["B3_pair_F1"] = statistics.mean(per); o["B3_pair_F1_pooled"] = prf(*T)[2]
        o.update({f"B4_{k}": v for k, v in text_given_boxes(f"{R}/llm/b4/{m}/pred").items()})
        out[m] = o
    return out


if __name__ == "__main__":
    N = {}
    st = json.load(open(os.path.join(REL, "stats.json")))
    N["dataset"] = {sp: {k: sum(st[n][k] for n in ds.pages(sp)) for k in ("symbols", "pipe_lines", "text_lines", "connections", "normally_closed")} | {"pages": len(ds.pages(sp))}
                    for sp in ("train", "test")}
    seeds = {"ours": ["rescorer_yvsX_light", "rescorer_yvsX_light_seed1", "rescorer_yvsX_light_seed2"],
             "frcnn": ["fasterrcnn_r50fpn_coco_oofsel", "fasterrcnn_r50fpn_coco_s1_oofsel", "fasterrcnn_r50fpn_coco_s2_oofsel"],
             "yolo": ["yolo11x_coco_oofsel", "yolo11x_coco_s1_oofsel", "yolo11x_coco_s2_oofsel"]}
    N["symbols"] = {}
    for k, files in seeds.items():
        te = [symbols(f"test_predictions_{f}.json") for f in files]; tr = [symbols(f"oof_predictions_{f}.json", TRAIN) for f in files]
        N["symbols"][k] = {"seeds_test": te, "seeds_train": tr, "test_F1": mean_sd([x["F1"] for x in te]), "test_macro_F1": mean_sd([x["macro_F1"] for x in te]),
                           "test_P": mean_sd([x["P"] for x in te]), "test_R": mean_sd([x["R"] for x in te]), "train_macro_F1": mean_sd([x["macro_F1"] for x in tr])}
        print(k, "symbols", round(N["symbols"][k]["test_F1"]["mean"], 3), flush=True)
    abl = {"full": "rescorer_yvsX_light", "first_stage_only": "yolo11x_coco_light_oofsel", "five_views": "rescorer_yvsF_light", "no_light_lines": "rescorer_yvsX",
           "no_pipe_tokens": "rescorer_yvsXnoline_light", "no_text_tokens": "rescorer_yvsXnotext_light", "no_pipe_no_text": "rescorer_yvsXnolt_light",
           "no_pid_pretraining": "rescorer_yvsXnopre_light", "convnext_imagenet": "rescorer_yvsXcn_light"}
    N["ablation"] = {k: {"test": symbols(f"test_predictions_{f}.json"), "train": symbols(f"oof_predictions_{f}.json", TRAIN)} for k, f in abl.items()}
    N["classes"] = classes("test_predictions_rescorer_yvsX_light_classes.json")
    gd = {"ours_seed0": "pipeline_v3_yvsX2", "ours_seed1": "pipeline_v3_yvsX2_seed1", "ours_seed2": "pipeline_v3_yvsX2_seed2",
          "frcnn": "pipeline_v3_baseline_frcnn", "yolo": "pipeline_v3_baseline_yolo"}
    N["graph"] = {k: graph(os.path.join(R, d)) for k, d in gd.items()}; N["lines"] = {k: lines(os.path.join(R, d)) for k, d in gd.items()}
    for k in ("edge", "pair"): N["graph"][f"ours_{k}_seeds"] = mean_sd([N["graph"][f"ours_seed{s}"][k]["macro_F1"] for s in range(3)])
    N["lines"]["ours_seeds"] = mean_sd([N["lines"][f"ours_seed{s}"]["macro_F1"] for s in range(3)])
    print("graph", round(N["graph"]["ours_seed0"]["edge"]["macro_F1"], 3), round(N["graph"]["ours_seed0"]["pair"]["macro_F1"], 3), flush=True)
    N["graph_reference"] = {"reference_symbols_our_lines": graph_scored("gt", os.path.join(R, "pipeline_v3_yvsX2")),
                            "our_symbols_reference_lines": graph_scored(os.path.join(SD, "test_predictions_rescorer_yvsX_light_graph2.json"), "gt")}
    N["text"] = {"ppocr": text(os.path.join(R, "text_ocr", "text")), "ppocr_given_boxes": text_given_boxes(f"{R}/llm/b4/PP-OCRv5/pred")}
    ref, _ = ds.classes(); P = S.load_symbol_preds(os.path.join(SD, "test_reference_boxes_classes.json")); c = a = t = 0
    for n in TEST:
        for j, p in enumerate(S.find_page(P, n)): r = ref[(n, j)]; t += 1; c += p["class"] == r[0]; a += p["actuator"] == r[1]
    N["classifier_given_boxes"] = {"class_accuracy": c / t, "actuator_accuracy": a / t, "boxes": t}     # ConvNeXt-Tiny classifier on the reference boxes
    N["vlm"] = vlm()
    json.dump(N, open(os.path.join(HERE, "numbers.json"), "w"), indent=1)
    print("wrote numbers.json")
