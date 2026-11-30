"""Baselines B1, B3 and B4 of ../llm_baselines.md with an open-weight vision-language model run locally (transformers).

  python vlm_baselines.py b4 [--model Qwen/Qwen3-VL-8B-Instruct] [--pages N]   # text recognition of the annotated text lines
  python vlm_baselines.py b1 --setting zero|legend                             # class / actuator / normal position of the annotated boxes
  python vlm_baselines.py b3                                                   # connections between numbered annotated symbols
  python vlm_baselines.py score b4|b1|b3                                       # scores (eval/score.py for b4 and b3)

Every request and raw response is kept in results/llm/<baseline>/<model>/<page>/<n>.json with the token counts.
Greedy decoding (temperature 0). A response that does not parse as the requested JSON is retried twice (sampling with
temperature 0.3 on the retries), then counted as an empty answer. Test pages only; no test label is in a prompt.
"""
import argparse, csv, io, json, os, re, sys, time
import cv2, numpy as np
from PIL import Image, ImageDraw, ImageFont
import cfg

R = os.path.join(cfg.RELEASE, "experiments", "results", "llm"); SP = json.load(open(cfg.SPLIT))
CLS = list(csv.DictReader(open(os.path.join(cfg.RELEASE, "symbol_classes", "classes.csv"))))
ACT = list(csv.DictReader(open(os.path.join(cfg.RELEASE, "symbol_classes", "actuators.csv"))))
_M = {}
REP = 1.0          # repetition penalty (1.0 = none); a run with another value is stored as <model>_rep<value>


def model(name):
    if name not in _M:
        import torch
        from transformers import AutoModelForImageTextToText, AutoProcessor
        m = AutoModelForImageTextToText.from_pretrained(name, dtype=torch.bfloat16, device_map="cuda:0").eval()
        _M[name] = (m, AutoProcessor.from_pretrained(name))
    return _M[name]


def ask(name, images, text, max_new=2048, sample=False):
    import torch
    m, p = model(name)
    msg = [{"role": "user", "content": [{"type": "image", "image": im} for im in images] + [{"type": "text", "text": text}]}]
    x = p.apply_chat_template(msg, tokenize=True, add_generation_prompt=True, return_dict=True, return_tensors="pt").to(m.device)
    with torch.no_grad():
        kw = dict(do_sample=True, temperature=0.3) if sample else dict(do_sample=False)
        if REP != 1.0: kw["repetition_penalty"] = REP
        o = m.generate(**x, max_new_tokens=max_new, **kw)
    out = p.batch_decode(o[:, x["input_ids"].shape[1]:], skip_special_tokens=True)[0]
    return out, int(x["input_ids"].shape[1]), int(o.shape[1] - x["input_ids"].shape[1])


def parse(s, key):
    s = re.sub(r"^```(json)?|```$", "", s.strip(), flags=re.M).strip()
    i, j = s.find("{"), s.rfind("}")
    try: d = json.loads(s[i:j + 1]); return d[key] if isinstance(d.get(key), list) else None
    except Exception: return None


def run(name, base, page, k, images, text, key, max_new=2048):
    d = os.path.join(R, base, tag(name), page); os.makedirs(d, exist_ok=True); f = f"{d}/{k:04d}.json"
    if os.path.exists(f):
        p = json.load(open(f))["parsed"]; return p[key] if isinstance(p, dict) else p
    tries = []
    for t in range(3):
        t0 = time.time(); out, nin, nout = ask(name, images, text, max_new, sample=t > 0)
        tries.append({"response": out, "tokens_in": nin, "tokens_out": nout, "seconds": round(time.time() - t0, 1)}); res = parse(out, key)
        if res is not None: break
    json.dump({"prompt": text, "n_images": len(images), "tries": tries, "parsed": res}, open(f, "w"), indent=1)
    return res


def tag(name): return name.split("/")[-1] + ("" if REP == 1.0 else f"_rep{REP}") + os.environ.get("RUN_SUFFIX", "")   # RUN_SUFFIX: a repeated run


def short(n): return n[7:] if n.startswith("pseudo_") else n


ROT = {"0": "0", "180": "180", "cw": "cw", "ccw": "ccw", "90cw": "cw", "90ccw": "ccw", "90clockwise": "cw", "90counterclockwise": "ccw"}


def fit(im, L):
    k = L / max(im.size); return im.resize((max(1, int(im.width * k)), max(1, int(im.height * k))), Image.LANCZOS) if k < 1 else im


# ---------------- B4: text recognition ----------------
def b4(name, npages):
    out = os.path.join(R, "b4", tag(name), "pred"); os.makedirs(out, exist_ok=True)
    prompt = ("Each image is one line of text cut from an engineering drawing (a nuclear plant P&ID). The text may be rotated "
              "by 0, 90 degrees clockwise (cw), 90 degrees counter-clockwise (ccw) or 180 degrees. For every image, read the text "
              "exactly as written (letters, digits, punctuation; no explanation) and give its rotation. The images are numbered "
              "in order; their ids are: {ids}. Answer only with JSON: "
              '{{"lines": [{{"id": <id>, "text": "<text>", "rot": "0|cw|ccw|180"}}, ...]}}')
    for n in SP["B_test"][:npages]:
        g = Image.open(f"{cfg.IMG}/{n}.png").convert("L"); items = json.load(open(os.path.join(cfg.RELEASE, "text", f"{n}.json")))["items"]
        items = [t for t in items if t["text"].strip() != "###"]; pred = []
        for k in range(0, len(items), 20):
            chunk = items[k:k + 20]; ims = []
            for t in chunk:
                x0, y0, x1, y1 = t["box"]; c = g.crop((max(0, x0 - 3), max(0, y0 - 3), x1 + 3, y1 + 3)).convert("RGB")
                if min(c.size) < 28: c = c.resize((int(c.width * 28 / min(c.size)) + 1, int(c.height * 28 / min(c.size)) + 1), Image.BICUBIC)
                ims.append(fit(c, 1024))
            res = run(name, "b4", short(n), k // 20, ims, prompt.format(ids=", ".join(str(t["id"]) for t in chunk)), "lines", 1536) or []
            got = {str(r.get("id")): r for r in res if isinstance(r, dict)}
            for t in chunk:
                r = got.get(str(t["id"]))
                if r: pred.append({"id": t["id"], "box": t["box"], "text": str(r.get("text", "")), "rot": ROT.get(re.sub(r"[^a-z0-9]", "", str(r.get("rot", "0")).lower()), str(r.get("rot", "0")))})
        json.dump({"items": pred}, open(f"{out}/{n}.json", "w")); print("B4", short(n), len(items), "lines,", len(pred), "answered", flush=True)


# ---------------- B1: classes of the annotated boxes ----------------
def class_prompt():
    cl = "\n".join(f"- {c['class']}: {c['definition']}" for c in CLS)
    ac = "\n".join(f"- {a['actuator']}: {a['definition']}" for a in ACT)
    return cl, ac


def legend_sheet():
    D = os.path.join(cfg.RELEASE, "symbol_classes", "class_reference"); F = ImageFont.truetype("/usr/share/fonts/truetype/dejavu/DejaVuSans.ttf", 14)
    tiles = []
    for c in CLS:
        f = os.path.join(D, f"{c['class']}.png")
        if not os.path.exists(f): continue
        im = fit(Image.open(f).convert("RGB"), 150); t = Image.new("RGB", (170, 190), "white"); t.paste(im, ((170 - im.width) // 2, 22))
        ImageDraw.Draw(t).text((3, 2), c["class"][:20], font=F, fill=(0, 0, 0)); tiles.append(t)
    cols = 8; S = Image.new("RGB", (170 * cols, 190 * ((len(tiles) + cols - 1) // cols)), "white")
    for i, t in enumerate(tiles): S.paste(t, ((i % cols) * 170, (i // cols) * 190))
    return S


def b1(name, setting, npages):
    out = os.path.join(R, f"b1_{setting}", tag(name), "pred.json"); cl, ac = class_prompt(); sheet = legend_sheet() if setting == "legend" else None
    prompt = ("You classify symbols of a nuclear plant P&ID (piping and instrumentation diagram). For each symbol there are two "
              "images, in order: a close crop with the symbol box drawn in red, then a wider crop around it (the same box in red) "
              "showing its tag and letters such as M, LO, LC, FO or FC. A valve together with its actuator and its tag circle is one box.\n"
              "Classes (name: definition):\n{cl}\n\nActuator of valves, dampers and pumps ('-' for every other class):\n{ac}\n\n"
              "Normal position of valves with a stem and of dampers: closed when the body is filled (solid or stippled) or marked "
              "LC / NC, otherwise open; 'n/a' for check, relief and other self-acting valves and for every other class.\n"
              "{legend}The symbols have the ids {ids} (two images each, in this order, starting with the first image). Answer only with JSON: "
              '{{"boxes": [{{"id": <id>, "class": "<class>", "actuator": "<actuator or ->", "normal_position": "open|closed|n/a"}}, ...]}}')
    leg = ("The LAST image is not a symbol: it is a legend sheet with one reference drawing per class, the class name above "
           "each drawing. Use it only to compare shapes; classify only the symbols.\n") if sheet else ""
    preds = json.load(open(out)) if os.path.exists(out) else {}
    for n in SP["B_test"][:npages]:
        g = Image.open(f"{cfg.IMG}/{n}.png").convert("RGB"); W, H = g.size
        boxes = [(i, [(cx - w / 2) * W, (cy - h / 2) * H, (cx + w / 2) * W, (cy + h / 2) * H]) for i, (cx, cy, w, h) in
                 enumerate(list(map(float, l.split()[1:5])) for l in open(f"{cfg.LAB}/{n}.txt") if l.strip())]
        for k in range(0, len(boxes), 10):
            chunk = boxes[k:k + 10]; ims = []
            for i, (x0, y0, x1, y1) in chunk:
                s = max(x1 - x0, y1 - y0); m = 0.08 * s
                for pad, L in ((m, 448), (s, 640)):
                    c = g.crop((max(0, x0 - pad), max(0, y0 - pad), min(W, x1 + pad), min(H, y1 + pad))).copy()
                    ImageDraw.Draw(c).rectangle([x0 - max(0, x0 - pad), y0 - max(0, y0 - pad), x1 - max(0, x0 - pad), y1 - max(0, y0 - pad)], outline=(255, 0, 0), width=2)
                    if min(c.size) < 64: c = c.resize((int(c.width * 64 / min(c.size)) + 1, int(c.height * 64 / min(c.size)) + 1), Image.BICUBIC)
                    ims.append(fit(c, L))
            if sheet: ims.append(sheet)
            res = run(name, f"b1_{setting}", short(n), k // 10, ims, prompt.format(cl=cl, ac=ac, legend=leg, ids=", ".join(str(i) for i, _ in chunk)), "boxes", 1536) or []
            for r in res:
                if isinstance(r, dict) and str(r.get("id", "")).isdigit(): preds[f"{n}|{int(r['id'])}"] = {k2: str(r.get(k2, "")) for k2 in ("class", "actuator", "normal_position")}
        json.dump(preds, open(out, "w")); print("B1", setting, short(n), len(boxes), "boxes", flush=True)


# ---------------- B3: connections between numbered symbols ----------------
def b3(name, npages):
    out = os.path.join(R, "b3", tag(name), "pred.json"); preds = json.load(open(out)) if os.path.exists(out) else {"pages": {}}
    F = ImageFont.truetype("/usr/share/fonts/truetype/dejavu/DejaVuSans-Bold.ttf", 34)
    prompt = ("This is a nuclear plant P&ID (piping and instrumentation diagram). Every symbol is marked with a red box and a "
              "red number. The first image is the whole page; the next images are tiles of the same page at full resolution "
              "(they overlap by 15%), so that you can follow a pipe from tile to tile. List every pair of numbered symbols that a "
              "pipe connects directly: following the pipe from one symbol you reach the other without passing through a third "
              "numbered symbol; pipes may branch at tees. Two pipes that cross are connected only where a filled dot is drawn at "
              "the crossing. Dashed signal lines are not pipes. Answer only with compact JSON on a single line, without spaces or "
              'line breaks: {"connections":[[<number>,<number>],...]}')
    for n in SP["B_test"][:npages]:
        g = Image.open(f"{cfg.IMG}/{n}.png").convert("RGB"); W, H = g.size; d = ImageDraw.Draw(g)
        boxes = [[(cx - w / 2) * W, (cy - h / 2) * H, (cx + w / 2) * W, (cy + h / 2) * H] for cx, cy, w, h in
                 (list(map(float, l.split()[1:5])) for l in open(f"{cfg.LAB}/{n}.txt") if l.strip())]
        for i, b in enumerate(boxes):
            d.rectangle(b, outline=(255, 0, 0), width=3); d.text((b[0], max(0, b[1] - 36)), str(i), font=F, fill=(255, 0, 0))
        cols, rows = (3, 2) if W >= H else (2, 3); tw, th = W / (cols - 0.15 * (cols - 1)), H / (rows - 0.15 * (rows - 1)); ims = [fit(g, 1600)]
        for r in range(rows):
            for c in range(cols):
                x0, y0 = c * tw * 0.85, r * th * 0.85; ims.append(fit(g.crop((int(x0), int(y0), int(min(W, x0 + tw)), int(min(H, y0 + th)))), 1280))
        res = run(name, "b3", short(n), 0, ims, prompt, "connections", 8192) or []
        pairs = [[int(a), int(b)] for a, b in (p for p in res if isinstance(p, (list, tuple)) and len(p) == 2)
                 if str(a).isdigit() and str(b).isdigit() and int(a) != int(b) and int(a) < len(boxes) and int(b) < len(boxes)]
        preds["pages"][short(n)] = {"connections": pairs}; json.dump(preds, open(out, "w")); print("B3", short(n), len(pairs), "pairs", flush=True)


# ---------------- scores of B1 ----------------
def score_b1(path):
    rows = {(r["page"], int(r["box_id"])): r for r in csv.DictReader(open(os.path.join(cfg.RELEASE, "symbol_classes", "symbol_classes.csv")))}
    ftr = [(tuple(r["class|actuator"].split("|")), r["ft_component_type"]) for r in csv.DictReader(open(os.path.join(cfg.RELEASE, "symbol_classes", "ft_component_types.csv")))]
    ft = dict(ftr); byc = {}
    for (c, a), t in ftr: byc.setdefault(c, set()).add(t)
    ftype = lambda c, a: ft[(c, a)] if (c, a) in ft else (next(iter(byc[c])) if len(byc.get(c, ())) == 1 else "?")   # the rule of eval/score.py
    P = json.load(open(path)); keys = [k for k in rows if k[0] in SP["B_test"]]
    yt = [rows[k]["class"] for k in keys]; yp = [P.get(f"{k[0]}|{k[1]}", {}).get("class", "") for k in keys]
    from sklearn.metrics import f1_score
    cnt = {c: yt.count(c) for c in set(yt)}; lab = sorted(c for c, v in cnt.items() if v >= 5)
    act = [(rows[k]["actuator"], P.get(f"{k[0]}|{k[1]}", {}).get("actuator", "")) for k in keys if rows[k]["actuator"] not in ("-", "")]
    both = np.mean([rows[k]["class"] == P.get(f"{k[0]}|{k[1]}", {}).get("class") and rows[k]["actuator"] == P.get(f"{k[0]}|{k[1]}", {}).get("actuator") for k in keys])
    pos = [(rows[k]["normal_position"], P.get(f"{k[0]}|{k[1]}", {}).get("normal_position", "")) for k in keys if rows[k]["normal_position"] in ("open", "closed")]
    ftt = [(rows[k]["ft_component_type"], ftype(P.get(f"{k[0]}|{k[1]}", {}).get("class"), P.get(f"{k[0]}|{k[1]}", {}).get("actuator")))
           for k in keys if rows[k]["ft_component_type"]]
    res = {"boxes": len(keys), "answered": sum(1 for p in yp if p), "class_accuracy": float(np.mean([a == b for a, b in zip(yt, yp)])),
           "class_macro_f1_5plus": float(f1_score(yt, yp, labels=lab, average="macro", zero_division=0)),
           "actuator_accuracy": float(np.mean([a == b for a, b in act])), "class_and_actuator": float(both),
           "ft_type_accuracy": float(np.mean([a == b for a, b in ftt])) if ftt else None,
           "open_closed_accuracy": float(np.mean([a == b for a, b in pos])) if pos else None}
    print(json.dumps(res, indent=1)); json.dump(res, open(path.replace("pred.json", "scores.json"), "w"), indent=1)


if __name__ == "__main__":
    ap = argparse.ArgumentParser(); ap.add_argument("task"); ap.add_argument("which", nargs="?")
    ap.add_argument("--model", default="Qwen/Qwen3-VL-8B-Instruct"); ap.add_argument("--setting", default="zero"); ap.add_argument("--pages", type=int, default=25); ap.add_argument("--rep", type=float, default=1.0)
    a = ap.parse_args(); REP = a.rep
    if a.task == "b4": b4(a.model, a.pages)
    elif a.task == "b1": b1(a.model, a.setting, a.pages)
    elif a.task == "b3": b3(a.model, a.pages)
    elif a.task == "score" and a.which == "b1": score_b1(os.path.join(R, f"b1_{a.setting}", tag(a.model), "pred.json"))
