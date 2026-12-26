"""The paper figures from numbers.json (collect_numbers.py), as PDF and PNG in figures/.

  python make_figures.py
"""
import json, os
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np

HERE = os.path.dirname(os.path.abspath(__file__)); OUT = os.path.join(HERE, "figures"); os.makedirs(OUT, exist_ok=True)
N = json.load(open(os.path.join(HERE, "numbers.json")))
C = {"ours": "#0B8060", "frcnn": "#2B5C9E", "yolo": "#B8652A", "vlm": "#7A4FA8", "ref": "#8A929B"}
NAME = {"ours": "Ours", "frcnn": "Faster R-CNN", "yolo": "YOLO11x", "vlm": "Best VLM"}
MODEL = {"Qwen3-VL-8B-Instruct": "Qwen3-VL-8B", "Qwen2.5-VL-7B-Instruct": "Qwen2.5-VL-7B", "InternVL3_5-8B-HF": "InternVL3.5-8B",
         "gemma-3-12b-it": "Gemma-3-12B", "llava-onevision-qwen2-7b-ov-hf": "LLaVA-OV-7B", "Llama-3.2-11B-Vision-Instruct": "Llama-3.2-11B-V"}
plt.rcParams.update({"font.size": 9, "axes.spines.top": False, "axes.spines.right": False, "axes.grid": True, "grid.alpha": 0.3, "grid.linewidth": 0.5,
                     "axes.axisbelow": True, "savefig.bbox": "tight", "savefig.dpi": 200})


def save(fig, name):
    for ext in ("pdf", "png"): fig.savefig(os.path.join(OUT, f"{name}.{ext}"))
    plt.close(fig)


s, g, L, V = N["symbols"], N["graph"], N["lines"], N["vlm"]
best = lambda key: max(v[key] for v in V.values())

# ---- Figure: the four tasks
tasks = ["Symbols F1", "Lines F1", "Text read rate", "Pair F1"]
vals = {"ours": [(s["ours"]["test_F1"]["mean"], s["ours"]["test_F1"]["sd"]), (L["ours_seeds"]["mean"], L["ours_seeds"]["sd"]),
                 (N["text"]["ppocr"]["read_rate"], 0), (g["ours_pair_seeds"]["mean"], g["ours_pair_seeds"]["sd"])],
        "frcnn": [(s["frcnn"]["test_F1"]["mean"], s["frcnn"]["test_F1"]["sd"]), None, None, (g["frcnn"]["pair"]["macro_F1"], 0)],
        "yolo": [(s["yolo"]["test_F1"]["mean"], s["yolo"]["test_F1"]["sd"]), None, None, (g["yolo"]["pair"]["macro_F1"], 0)],
        "vlm": [(best("B6_symbols_F1"), 0), (best("B7_lines_F1"), 0), (best("B8_read_rate"), 0), (best("B3_pair_F1"), 0)]}
fig, ax = plt.subplots(figsize=(6.4, 2.8)); w = 0.2
for i, k in enumerate(vals):
    for j, v in enumerate(vals[k]):
        if v is None: continue
        x = j + (i - 1.5) * w; ax.bar(x, v[0], w * 0.92, color=C[k], yerr=v[1] if v[1] else None, capsize=2, error_kw={"lw": 0.8}, label=NAME[k] if j == 0 else None)
        ax.text(x, v[0] + (v[1] or 0) + 0.015, f"{v[0]:.2f}", ha="center", va="bottom", fontsize=6.5)
ax.set_xticks(range(4)); ax.set_xticklabels(tasks); ax.set_ylim(0, 1.05); ax.set_ylabel("Test pages (25)"); ax.grid(axis="x", visible=False)
ax.legend(ncol=4, frameon=False, loc="upper center", bbox_to_anchor=(0.5, 1.18), fontsize=8)
ax.text(1.0, -0.2, "Ours: mean ± std of 3 seeds. Pair F1 of the VLM: given the reference symbol boxes.", transform=ax.transAxes, ha="right", fontsize=6.5, color="#555")
save(fig, "fig_tasks")

# ---- Figure: three seeds of the symbol detectors
fig, ax = plt.subplots(figsize=(4.2, 1.9))
for i, k in enumerate(("yolo", "frcnn", "ours")):
    v = s[k]["test_F1"]["values"]; ax.scatter(v, [i] * 3, s=26, color=C[k], zorder=3, edgecolor="white", linewidth=0.6)
    m = s[k]["test_F1"]["mean"]; ax.plot([m, m], [i - 0.25, i + 0.25], color=C[k], lw=2); ax.plot([min(v), max(v)], [i, i], color=C[k], lw=1, alpha=0.5)
    ax.text(max(v) + 0.004, i, f"{m:.3f} ± {s[k]['test_F1']['sd']:.3f}", va="center", fontsize=7.5)
ax.set_yticks(range(3)); ax.set_yticklabels(["YOLO11x", "Faster R-CNN", "Ours"]); ax.set_xlabel("Symbol detection, pooled F1 (test, per seed)"); ax.set_xlim(0.80, 0.94)
ax.grid(axis="y", visible=False); save(fig, "fig_seeds")

# ---- Figure: ablation (difference to the full model, test and training)
A = N["ablation"]; order = ["first_stage_only", "no_pipe_tokens", "no_pid_pretraining", "five_views", "convnext_imagenet", "no_pipe_no_text", "no_text_tokens", "no_light_lines"]
lab = {"first_stage_only": "First stage only", "no_pipe_tokens": "No pipe tokens", "no_pid_pretraining": "No P&ID pretraining", "five_views": "Five views",
       "convnext_imagenet": "ConvNeXt-T (ImageNet)", "no_pipe_no_text": "No pipe, no text", "no_text_tokens": "No text tokens", "no_light_lines": "No light-line correction"}
fig, axs = plt.subplots(1, 2, figsize=(6.4, 2.5), sharey=True)
for ax, (part, key, sd) in zip(axs, (("test", "F1", 0.026), ("train", "macro_F1", 0.015))):
    d = [A[k][part][key] - A["full"][part][key] for k in order]; y = np.arange(len(order))[::-1]
    ax.axvspan(-sd, sd, color="#000", alpha=0.06, lw=0); ax.barh(y, d, color=[C["yolo"] if v < 0 else C["ours"] for v in d], height=0.62)
    for yy, v in zip(y, d): ax.text(v + (0.002 if v >= 0 else -0.002), yy, f"{v:+.3f}", va="center", ha="left" if v >= 0 else "right", fontsize=6.5)
    ax.axvline(0, color="#333", lw=0.8); ax.set_xlim(-0.085, 0.02); ax.grid(axis="y", visible=False)
    ax.set_title(f"{'Test, pooled F1' if part == 'test' else 'Training, out of fold, macro F1'} (full {A['full'][part][key]:.3f})", fontsize=8)
axs[0].set_yticks(np.arange(len(order))[::-1]); axs[0].set_yticklabels([lab[k] for k in order])
fig.text(0.99, -0.03, "Shaded: ± one standard deviation between seeds.", ha="right", fontsize=6.5, color="#555")
save(fig, "fig_ablation")

# ---- Figure: connectivity with the same pipeline and with reference inputs
GR = N["graph_reference"]
rows = [("Ours (3 seeds)", g["ours_edge_seeds"]["mean"], g["ours_edge_seeds"]["sd"], g["ours_pair_seeds"]["mean"], g["ours_pair_seeds"]["sd"], C["ours"]),
        ("Faster R-CNN symbols", g["frcnn"]["edge"]["macro_F1"], 0, g["frcnn"]["pair"]["macro_F1"], 0, C["frcnn"]),
        ("YOLO11x symbols", g["yolo"]["edge"]["macro_F1"], 0, g["yolo"]["pair"]["macro_F1"], 0, C["yolo"]),
        ("Reference symbols", GR["reference_symbols_our_lines"]["edge"]["macro_F1"], 0, GR["reference_symbols_our_lines"]["pair"]["macro_F1"], 0, C["ref"]),
        ("Reference lines", GR["our_symbols_reference_lines"]["edge"]["macro_F1"], 0, GR["our_symbols_reference_lines"]["pair"]["macro_F1"], 0, C["ref"])]
fig, axs = plt.subplots(1, 2, figsize=(6.4, 2.2), sharey=True)
for ax, (t, i) in zip(axs, (("Edge F1", 1), ("Pair F1", 3))):
    y = np.arange(len(rows))[::-1]
    for yy, r in zip(y, rows):
        ax.barh(yy, r[i], color=r[5], height=0.62, xerr=r[i + 1] or None, capsize=2, error_kw={"lw": 0.8}, hatch="//" if r[5] == C["ref"] else None, edgecolor="white")
        ax.text(r[i] + (r[i + 1] or 0) + 0.008, yy, f"{r[i]:.3f}", va="center", fontsize=7)
    ax.set_xlim(0.6, 0.92); ax.set_title(t, fontsize=8); ax.grid(axis="y", visible=False)
axs[0].set_yticks(np.arange(len(rows))[::-1]); axs[0].set_yticklabels([r[0] for r in rows])
fig.text(0.99, -0.04, "Same pipeline; hatched: one input replaced by the reference annotation (upper bounds of each part).", ha="right", fontsize=6.5, color="#555")
save(fig, "fig_connectivity")

# ---- Figure: VLM heat map
cols = [("B6_symbols_F1", "B6\nsymbols"), ("B7_lines_F1", "B7\nlines"), ("B8_read_rate", "B8\ntext"), ("B4_exact", "B4\nread boxes"),
        ("B1_class_zero", "B1\nclass"), ("B1_actuator_zero", "B1\nactuator"), ("B3_pair_F1", "B3\npairs")]
ours = [s["ours"]["seeds_test"][0]["F1"], L["ours_seed0"]["macro_F1"], N["text"]["ppocr"]["read_rate"], N["text"]["ppocr_given_boxes"]["exact"],
        N["classifier_given_boxes"]["class_accuracy"], N["classifier_given_boxes"]["actuator_accuracy"], GR["reference_symbols_our_lines"]["pair"]["macro_F1"]]
M = np.array([[V[m][k] for k, _ in cols] for m in V] + [ours]); names = [MODEL[m] for m in V] + ["Ours"]
fig, ax = plt.subplots(figsize=(5.6, 2.9)); im = ax.imshow(M, cmap="Greens", vmin=0, vmax=1, aspect="auto")
for i in range(M.shape[0]):
    for j in range(M.shape[1]): ax.text(j, i, f"{M[i, j]:.2f}", ha="center", va="center", fontsize=7, color="white" if M[i, j] > 0.6 else "#222")
ax.set_xticks(range(len(cols))); ax.set_xticklabels([c[1] for c in cols], fontsize=7); ax.set_yticks(range(len(names))); ax.set_yticklabels(names, fontsize=7.5)
ax.axhline(len(names) - 1.5, color="#333", lw=1); ax.grid(False); ax.tick_params(length=0)
for sp in ax.spines.values(): sp.set_visible(False)
cb = fig.colorbar(im, ax=ax, fraction=0.04, pad=0.02); cb.ax.tick_params(labelsize=7)
fig.text(0.02, -0.05, "B6-B8: find the objects on 640 px tiles. B4, B1, B3: given the reference boxes (zero-shot for B1).", fontsize=6.5, color="#555")
save(fig, "fig_vlm")

# ---- Figure: per page, pair F1 against the number of reference pairs
import sys
sys.path.insert(0, os.path.join(os.path.dirname(HERE), "eval")); import score as S
st = json.load(open(os.path.join(os.path.dirname(os.path.dirname(HERE)), "stats.json"))); pp = g["ours_seed0"]["per_page"]
x = [st[n]["connections"] for n in pp]; y = [pp[n]["pair_F1"] for n in pp]
fig, ax = plt.subplots(figsize=(4.2, 2.6)); ax.scatter(x, y, s=18, color=C["ours"], edgecolor="white", linewidth=0.5, zorder=3); ax.set_xscale("log")
short = lambda n: n[7:].split("_NUREG")[0].split(" Design")[0].replace("_", " ")[:26]
for n in sorted(pp, key=lambda n: pp[n]["pair_F1"])[:4]: ax.annotate(short(n), (st[n]["connections"], pp[n]["pair_F1"]), fontsize=6, xytext=(4, 2), textcoords="offset points")
ax.set_xlabel("Reference symbol pairs on the page (log)"); ax.set_ylabel("Pair F1 (seed 0)"); ax.set_ylim(0, 1.05)
save(fig, "fig_per_page")
print("figures written to", OUT)
