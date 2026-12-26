"""The paper tables from numbers.json (collect_numbers.py): tables.md (Markdown) and tables.tex (LaTeX, booktabs).

  python make_tables.py
"""
import json, os

HERE = os.path.dirname(os.path.abspath(__file__)); N = json.load(open(os.path.join(HERE, "numbers.json")))
f3 = lambda v: "-" if v is None else f"{v:.3f}"
ms = lambda d: f"{d['mean']:.3f} ± {d['sd']:.3f}"
MODEL = {"Qwen3-VL-8B-Instruct": "Qwen3-VL-8B", "Qwen2.5-VL-7B-Instruct": "Qwen2.5-VL-7B", "InternVL3_5-8B-HF": "InternVL3.5-8B",
         "gemma-3-12b-it": "Gemma-3-12B", "llava-onevision-qwen2-7b-ov-hf": "LLaVA-OneVision-7B", "Llama-3.2-11B-Vision-Instruct": "Llama-3.2-11B-Vision"}
T = []          # (title, caption, header, rows)


def table(title, caption, header, rows): T.append((title, caption, header, rows))


d = N["dataset"]
table("Table 1. Dataset", "65 verified pages of nuclear P&IDs, split by system drawing; the training pages form 4 folds by document.",
      ["", "Pages", "Symbol boxes", "Pipe segments", "Text lines", "Connected symbol pairs", "Normally closed"],
      [[k.capitalize(), d[k]["pages"], d[k]["symbols"], d[k]["pipe_lines"], d[k]["text_lines"], d[k]["connections"], d[k]["normally_closed"]] for k in ("train", "test")])

s, g, L, V = N["symbols"], N["graph"], N["lines"], N["vlm"]
best = lambda key: max(V.values(), key=lambda v: v[key])[key]
bestm = lambda key: MODEL[max(V, key=lambda m: V[m][key])]
table("Table 2. Main results on the 25 test pages",
      "Ours: mean ± std over 3 seeds (seed 0 in brackets). Symbols: pooled F1 at IoU 0.5; lines, edges and pairs: F1 averaged over pages. "
      "Faster R-CNN and YOLO11x are trained on the same 40 pages with the same fold selection; for edges and pairs their symbols are put into our "
      "pipeline (seed 0). VLMs: the best of six open models, on 640 px tiles (symbols, lines, text) or given the reference symbol boxes (pairs).",
      ["Method", "Symbols F1", "Lines F1", "Text read rate", "Edge F1", "Pair F1"],
      [["Ours", f"{ms(s['ours']['test_F1'])} ({s['ours']['test_F1']['values'][0]:.3f})", f"{ms(L['ours_seeds'])} ({L['ours_seed0']['macro_F1']:.3f})",
        f3(N["text"]["ppocr"]["read_rate"]), f"{ms(g['ours_edge_seeds'])} ({g['ours_seed0']['edge']['macro_F1']:.3f})", f"{ms(g['ours_pair_seeds'])} ({g['ours_seed0']['pair']['macro_F1']:.3f})"],
       ["Faster R-CNN (R50-FPN v2)", ms(s["frcnn"]["test_F1"]), "-", "-", f3(g["frcnn"]["edge"]["macro_F1"]), f3(g["frcnn"]["pair"]["macro_F1"])],
       ["YOLO11x", ms(s["yolo"]["test_F1"]), "-", "-", f3(g["yolo"]["edge"]["macro_F1"]), f3(g["yolo"]["pair"]["macro_F1"])],
       ["Best VLM", f"{best('B6_symbols_F1'):.3f} ({bestm('B6_symbols_F1')})", f"{best('B7_lines_F1'):.3f} ({bestm('B7_lines_F1')})",
        f"{best('B8_read_rate'):.3f} ({bestm('B8_read_rate')})", "-", f"{best('B3_pair_F1'):.3f} ({bestm('B3_pair_F1')})"]])

rows = []
for k, name in (("ours", "Ours"), ("frcnn", "Faster R-CNN"), ("yolo", "YOLO11x")):
    v = s[k]; rows.append([name] + [f3(x) for x in v["test_F1"]["values"]] + [ms(v["test_F1"]), ms(v["test_macro_F1"]), f3(v["test_P"]["mean"]), f3(v["test_R"]["mean"]), ms(v["train_macro_F1"])])
table("Table 3. Symbol detection, three seeds", "Every model of every seed retrained (4 fold models + 1 on all 40 training pages); thresholds chosen on the training pages out of fold.",
      ["Method", "Seed 0", "Seed 1", "Seed 2", "Pooled F1", "Macro F1", "P", "R", "Training F1 (macro, out of fold)"], rows)

A = N["ablation"]; names = {"full": "Full model", "first_stage_only": "First stage only (YOLO11x)", "five_views": "Five views (without x0.5, x0.33)",
                            "no_light_lines": "Without the light-line correction", "no_pipe_tokens": "Without pipe tokens", "no_text_tokens": "Without text tokens",
                            "no_pipe_no_text": "Without pipe and text tokens", "no_pid_pretraining": "Crop encoder without P&ID pretraining",
                            "convnext_imagenet": "ConvNeXt-Tiny crop encoder (ImageNet)"}
table("Table 4. Ablation of the symbol detector (seed 0)",
      "Each setting retrained with its own selection on the training pages. The seeds differ by about 0.026 (test) and 0.015 (training) in F1, so smaller differences are not reliable.",
      ["Setting", "Test pooled F1", "P", "R", "Training F1 (macro)"],
      [[names[k], f3(v["test"]["F1"]), f3(v["test"]["P"]), f3(v["test"]["R"]), f3(v["train"]["macro_F1"])] for k, v in A.items()])

GR = N["graph_reference"]
table("Table 5. Connectivity on the test pages", "Edge F1: symbols at IoU 0.5 and junctions within 20 px. Pair F1: symbols connected through pipes. Macro over pages (pooled in brackets).",
      ["Symbols / lines", "Edge F1", "Pair F1", "Lines F1"],
      [["Ours, seed 0", f"{g['ours_seed0']['edge']['macro_F1']:.3f} ({g['ours_seed0']['edge']['F1']:.3f})", f"{g['ours_seed0']['pair']['macro_F1']:.3f} ({g['ours_seed0']['pair']['F1']:.3f})", f3(L["ours_seed0"]["macro_F1"])],
       ["Ours, 3 seeds", ms(g["ours_edge_seeds"]), ms(g["ours_pair_seeds"]), ms(L["ours_seeds"])],
       ["Faster R-CNN symbols, same pipeline", f"{g['frcnn']['edge']['macro_F1']:.3f} ({g['frcnn']['edge']['F1']:.3f})", f"{g['frcnn']['pair']['macro_F1']:.3f} ({g['frcnn']['pair']['F1']:.3f})", f3(L["frcnn"]["macro_F1"])],
       ["YOLO11x symbols, same pipeline", f"{g['yolo']['edge']['macro_F1']:.3f} ({g['yolo']['edge']['F1']:.3f})", f"{g['yolo']['pair']['macro_F1']:.3f} ({g['yolo']['pair']['F1']:.3f})", f3(L["yolo"]["macro_F1"])],
       ["Reference symbols, our lines", f"{GR['reference_symbols_our_lines']['edge']['macro_F1']:.3f}", f"{GR['reference_symbols_our_lines']['pair']['macro_F1']:.3f}", "-"],
       ["Our symbols, reference lines (no graph classifier)", f"{GR['our_symbols_reference_lines']['edge']['macro_F1']:.3f}", f"{GR['our_symbols_reference_lines']['pair']['macro_F1']:.3f}", "-"]])

rows = [[MODEL[m], f3(v["B6_symbols_F1"]), f3(v["B7_lines_F1"]), f3(v["B8_read_rate"]), f3(v["B4_exact"]), f"{v['B1_class_zero']:.3f} / {v['B1_class_legend']:.3f}",
         f"{v['B1_actuator_zero']:.3f} / {v['B1_actuator_legend']:.3f}", f3(v["B3_pair_F1"])] for m, v in V.items()]
rows.append(["Ours", f3(s["ours"]["seeds_test"][0]["F1"]), f3(L["ours_seed0"]["macro_F1"]), f3(N["text"]["ppocr"]["read_rate"]), f3(N["text"]["ppocr_given_boxes"]["exact"]),
             f3(N["classifier_given_boxes"]["class_accuracy"]), f3(N["classifier_given_boxes"]["actuator_accuracy"]), f3(GR["reference_symbols_our_lines"]["pair"]["macro_F1"])])
table("Table 6. Vision-language models on the test pages",
      "B6 symbol detection (pooled F1), B7 pipe lines (F1), B8 text read rate: the model finds the objects on 640 px tiles of the page. B4 exact reading, B1 class and "
      "actuator accuracy (zero-shot / with the legend) and B3 pair F1: the model is given the reference boxes. Ours: the symbol detector (seed 0), the lines, PP-OCRv5, "
      "the ConvNeXt-Tiny classifier on the reference boxes, and our graph on the reference symbols.",
      ["Model", "B6 symbols", "B7 lines", "B8 text", "B4 exact", "B1 class", "B1 actuator", "B3 pairs"], rows)

tx, tb = N["text"]["ppocr"], N["text"]["ppocr_given_boxes"]
table("Table 7. Text (PP-OCRv5, no training)", "Whole pages read at 0 and +-90 degrees; read rate: reference lines with a reading that covers half of the box and matches exactly.",
      ["", "Detection P", "Detection R", "Exact", "CER", "Direction", "Read rate (macro / pooled)"],
      [["Whole page", f3(tx["det_P"]), f3(tx["det_R"]), f3(tx["exact"]), f3(tx["cer"]), f3(tx["direction"]), f"{tx['read_rate']:.3f} / {tx['read_rate_pooled']:.3f}"],
       ["Given the reference boxes (B4)", "-", "-", f3(tb["exact"]), f3(tb["cer"]), f3(tb["direction"]), "-"]])


def md():
    out = ["# Paper tables", "", "Generated by `make_tables.py` from `numbers.json` (`collect_numbers.py`). Test pages: the 25 pages of `../split.json`.", ""]
    for title, cap, head, rows in T:
        out += [f"## {title}", "", cap, "", "| " + " | ".join(head) + " |", "|" + "---|" * len(head)] + ["| " + " | ".join(str(c) for c in r) + " |" for r in rows] + [""]
    return "\n".join(out)


def tex():
    esc = lambda x: str(x).replace("&", "\\&").replace("±", "$\\pm$").replace("%", "\\%").replace("_", "\\_")
    out = ["% Generated by make_tables.py from numbers.json; needs \\usepackage{booktabs}", ""]
    for title, cap, head, rows in T:
        out += ["\\begin{table}[t]", "\\centering\\small", f"\\caption{{{esc(title.split('. ', 1)[1])}. {esc(cap)}}}", f"\\begin{{tabular}}{{l{'c' * (len(head) - 1)}}}", "\\toprule",
                " & ".join(esc(h) for h in head) + " \\\\", "\\midrule"] + [" & ".join(esc(c) for c in r) + " \\\\" for r in rows] + ["\\bottomrule", "\\end{tabular}", "\\end{table}", ""]
    return "\n".join(out)


if __name__ == "__main__":
    open(os.path.join(HERE, "tables.md"), "w").write(md()); open(os.path.join(HERE, "tables.tex"), "w").write(tex()); print("wrote tables.md, tables.tex,", len(T), "tables")
