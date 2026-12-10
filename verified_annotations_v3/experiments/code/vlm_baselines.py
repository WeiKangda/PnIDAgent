"""Baselines B1, B3 and B4 of ../llm_baselines.md with an open-weight vision-language model run locally (transformers).

  python vlm_baselines.py b4 [--model Qwen/Qwen3-VL-8B-Instruct] [--pages N]   # text recognition of the annotated text lines
  python vlm_baselines.py b1 --setting zero|legend                             # class / actuator / normal position of the annotated boxes
  python vlm_baselines.py b3                                                   # connections between numbered annotated symbols
  python vlm_baselines.py score b4|b1|b3                                       # scores (eval/score.py for b4 and b3)

Every request and raw response is kept in results/llm/<baseline>/<model>/<page>/<n>.json with the token counts.
Greedy decoding (temperature 0). A response that does not parse as the requested JSON is retried twice (sampling with
temperature 0.3 on the retries), then counted as an empty answer. Test pages only; no test label is in a prompt.

Generation also stops when the answer has fallen into a loop: its last P tokens repeated 4 times in a row, P * 4 >= 200
tokens (checked every 16 tokens; "stopped_loop" in the saved try). Such an answer never closes its JSON, so it fails to
parse either way. On all saved Qwen3-VL-8B answers (B1, B3, B4; the runs made before this rule) the rule never fires on an
answer that parsed, and it would have cut 87% of the generated tokens of the B3 answers that failed. Models other than
Qwen3-VL-8B were run with it.
It also stops when the last 50 number pairs of the answer count upwards in a chain ([k,k+1],[k+1,k+2],...), the way
Llama-3.2-Vision fills its B3 answers up to the token limit. On the saved B3 answers this fires on no answer that parsed
except one of Qwen2.5-VL-7B (Compressed Air system, 962 counting pairs that happened to close), and that page was run
again with the rule, so that every model is scored under the same rule.

Other models: any model of transformers' AutoModelForImageTextToText with a chat template (e.g. Qwen/Qwen2.5-VL-7B-Instruct,
OpenGVLab/InternVL3_5-8B-HF, unsloth/Llama-3.2-11B-Vision-Instruct = meta-llama's weights); VLM_DEVICE_MAP=auto spreads a
model that does not fit one GPU over the visible GPUs (VLM_MAX_MEMORY caps the weights per GPU, leaving room for the
activations: Llama-3.2-Vision was run with {"0": "8GiB", "1": "22GiB"}, its vision encoder on GPU 0) and VLM_VISION_CHUNK
encodes the images of a request in groups (Llama-3.2-Vision: 4 images at a time; its vision encoder treats every image
on its own, so this changes only the memory, not the result); VLM_IMAGE_KW sets image-processor options as JSON (InternVL was run
with {"crop_to_patches": true}: the dynamic tiling into up to 12 tiles of 448 px of its model card; without it every image
is shrunk to one 448 px tile). InternVL: at most 2 tiles per image for the crops of B4 and B1 (20 or 21 images per
request; 12 tiles each would not fit a 24 GB GPU) and 12 for the page images of B3 (VLM_IMAGE_KW_B3).
"""
import argparse, csv, io, json, os, re, sys, time
import numpy as np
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
        mm = {int(k) if k.isdigit() else k: v for k, v in json.loads(os.environ.get("VLM_MAX_MEMORY", "{}")).items()} or None   # e.g. {"0": "8GiB", "1": "22GiB"}
        m = AutoModelForImageTextToText.from_pretrained(name, dtype=torch.bfloat16, device_map=os.environ.get("VLM_DEVICE_MAP", "cuda:0"), max_memory=mm).eval()
        ch = int(os.environ.get("VLM_VISION_CHUNK", "0"))
        if ch and hasattr(getattr(m, "model", m), "vision_model"):        # Llama-3.2-Vision: encode the images in chunks of ch
            vm = m.model.vision_model; full = vm.forward                  # (each image is encoded on its own, so the result is the same)
            def chunked(pixel_values=None, aspect_ratio_ids=None, aspect_ratio_mask=None, **kw):
                n = pixel_values.shape[1]
                if n <= ch: return full(pixel_values=pixel_values, aspect_ratio_ids=aspect_ratio_ids, aspect_ratio_mask=aspect_ratio_mask, **kw)
                from transformers.modeling_outputs import BaseModelOutput
                outs = [full(pixel_values=pixel_values[:, i:i + ch], aspect_ratio_ids=aspect_ratio_ids[:, i:i + ch],
                             aspect_ratio_mask=aspect_ratio_mask[:, i:i + ch], **kw).last_hidden_state for i in range(0, n, ch)]
                return BaseModelOutput(last_hidden_state=torch.cat(outs, 1))
            vm.forward = chunked
        p = AutoProcessor.from_pretrained(name)
        for k, v in json.loads(os.environ.get("VLM_IMAGE_KW", "{}")).items(): setattr(p.image_processor, k, v)   # e.g. InternVL: {"crop_to_patches": true}
        _M[name] = (m, p)
    return _M[name]


def loop_at_end(ids, minrep=4, minspan=200, pmin=4, pmax=400):
    """True when the last P tokens repeat minrep times in a row for some P with P * minrep >= minspan."""
    n = len(ids)
    for P in range(max(pmin, (minspan + minrep - 1) // minrep), min(pmax, n // minrep) + 1):
        blk = ids[n - P:]
        if all(ids[n - (k + 1) * P:n - k * P] == blk for k in range(1, minrep)): return True
    return False


PAIR = re.compile(r'\[\s*"?(\d+)"?\s*,\s*"?(\d+)"?\s*\]')


def counting_at_end(text, need=50):
    """True when the last `need` pairs of the text are a counting chain [k,k+1],[k+1,k+2],... (a B3 answer that
    enumerates numbers instead of reading the drawing)."""
    ps = [(int(a), int(b)) for a, b in PAIR.findall(text)][-need:]
    return len(ps) >= need and all(b == a + 1 for a, b in ps) and all(ps[i + 1][0] == ps[i][1] for i in range(need - 1))


class LoopStop:
    def __init__(self, start, tok=None): self.start, self.fired, self.tok = start, False, tok
    def __call__(self, input_ids, scores, **kw):
        g = input_ids[0, self.start:]
        if len(g) >= 200 and len(g) % 16 == 0:
            if loop_at_end(g.tolist()) or (self.tok is not None and counting_at_end(self.tok.decode(g[-1500:], skip_special_tokens=True))): self.fired = True
        return self.fired


def ask(name, images, text, max_new=2048, sample=False):
    import torch
    from transformers import StoppingCriteriaList
    m, p = model(name)
    msg = [{"role": "user", "content": [{"type": "image", "image": im} for im in images] + [{"type": "text", "text": text}]}]
    x = p.apply_chat_template(msg, tokenize=True, add_generation_prompt=True, return_dict=True, return_tensors="pt").to(m.device)
    for k in [k for k in x if k.startswith("pixel_values") and x[k].is_floating_point()]: x[k] = x[k].to(m.dtype)   # as the models cast inside (Gemma 3 does not)
    with torch.no_grad():
        kw = dict(do_sample=True, temperature=0.3) if sample else dict(do_sample=False)
        if REP != 1.0: kw["repetition_penalty"] = REP
        stop = LoopStop(x["input_ids"].shape[1], getattr(p, "tokenizer", None))
        o = m.generate(**x, max_new_tokens=max_new, stopping_criteria=StoppingCriteriaList([stop]), **kw)
    out = p.batch_decode(o[:, x["input_ids"].shape[1]:], skip_special_tokens=True)[0]
    ASK_LOOP[0] = stop.fired
    return out, int(x["input_ids"].shape[1]), int(o.shape[1] - x["input_ids"].shape[1])


ASK_LOOP = [False]


def parse(s, key):
    """The list under `key` of the JSON object in the answer; a bare JSON list (the object left out) is accepted too, and
    an object that only lacks its closing brackets."""
    s = re.sub(r"^```(json)?|```$", "", s.strip(), flags=re.M).strip()
    i, j = s.find("{"), s.rfind("}")
    for tail in ("", "}", "]}"):                     # an object that only lacks its closing brackets is completed
        try:
            d = json.loads(s[i:j + 1] if not tail else s[i:].rstrip() + tail)
            if isinstance(d, dict) and isinstance(d.get(key), list): return d[key]
        except Exception: pass
    i, j = s.find("["), s.rfind("]")
    try:
        d = json.loads(s[i:j + 1])
        return d if isinstance(d, list) and i < (s.find("{") if "{" in s else len(s)) else None
    except Exception: return None


def run(name, base, page, k, images, text, key, max_new=2048):
    d = os.path.join(R, base, tag(name), page); os.makedirs(d, exist_ok=True); f = f"{d}/{k:04d}.json"
    NT = int(os.environ.get("VLM_TRIES", 3))     # VLM_TRIES=1: only the first (greedy) answer counts, no re-asking (B6-B8)
    if os.path.exists(f):
        c = json.load(open(f)); p = c["parsed"] if NT >= 3 else None
        for t in (c.get("tries") or [])[:NT] if p is None else []:                   # re-read with the current parser:
            p = None if t.get("stopped_loop") else parse(t["response"], key)          # the first try that parses
            if p is not None: break
        return p[key] if isinstance(p, dict) else p
    tries = []
    for t in range(NT):
        t0 = time.time(); out, nin, nout = ask(name, images, text, max_new, sample=t > 0)
        tries.append({"response": out, "tokens_in": nin, "tokens_out": nout, "seconds": round(time.time() - t0, 1), "stopped_loop": ASK_LOOP[0]})
        res = None if ASK_LOOP[0] else parse(out, key)          # an answer stopped in a loop counts as unparsed, as it would at the limit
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
    pages = SP["B_test"][:npages]
    for n in (pages[::-1] if os.environ.get("VLM_REVERSE") == "1" else pages):   # VLM_REVERSE=1: a second GPU works from the other end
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
        if os.path.exists(out): preds = {**json.load(open(out)), **preds}      # keep what another process wrote meanwhile
        json.dump(preds, open(out, "w")); print("B1", setting, short(n), len(boxes), "boxes", flush=True)


# ---------------- B3: connections between numbered symbols ----------------
def b3(name, npages):
    out = os.path.join(R, "b3", tag(name), "pred.json"); preds = json.load(open(out)) if os.path.exists(out) else {"pages": {}}
    for k, v in json.loads(os.environ.get("VLM_IMAGE_KW_B3", "{}")).items(): setattr(model(name)[1].image_processor, k, v)   # B3 only (whole pages)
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


# ---------------- B6 / B7 / B8: symbols, pipe lines and text from the model, on tiles of the page ----------------
def page_tiles(W, H, T=1280, ov=0.1):
    """Tile origins and sizes covering a W x H page with tiles of at most T px overlapping by ov."""
    def axis(L):
        n = max(1, int(np.ceil((L - T * ov) / (T * (1 - ov))))); size = min(L, T)
        return [int(round(i * (L - size) / max(1, n - 1))) if n > 1 else 0 for i in range(n)], size
    xs, tw = axis(W); ys, th = axis(H); return [(x, y, tw, th) for y in ys for x in xs]


def coord_mode(name):
    """How the model writes boxes: Qwen2.5-VL in pixels of its (resized) input image, the others in a 0-1000 scale."""
    return os.environ.get("VLM_COORD") or ("abs" if "Qwen2.5" in name else "rel1000")


def tile_image(g, x, y, w, h, mode):
    im = g.crop((x, y, x + w, y + h))
    if mode == "abs":                    # sizes that are multiples of 28, so that the processor does not resize again
        nw, nh = max(28, w // 28 * 28), max(28, h // 28 * 28); im = im.resize((nw, nh), Image.LANCZOS)
    return im


def to_page(v, x, y, w, h, im, mode):
    """Model coordinates of a tile -> page pixels."""
    if mode == "abs": sx, sy = w / im.width, h / im.height
    else: sx, sy = w / 1000.0, h / 1000.0
    return [x + v[0] * sx, y + v[1] * sy, x + v[2] * sx, y + v[3] * sy]


COORD_TEXT = {"abs": "in pixels of this image (x from the left edge, y from the top edge)",
              "rel1000": "on a 0-1000 scale of this image (0,0 is the top left corner, 1000,1000 the bottom right)"}


def grounded(res):
    """[(box, item)] from an answer in the grounding format of Qwen-VL ([{"bbox_2d": [...], ...}]), plain [x1,y1,x2,y2] lists,
    or objects with x1 / y1 / x2 / y2 or x / y / width / height (LLaVA-OneVision, InternVL)."""
    out = []
    for r_ in res or []:
        try:
            b = r_.get("bbox_2d", r_.get("box", r_.get("bbox"))) if isinstance(r_, dict) else r_
            if b is None and isinstance(r_, dict):                                      # other box keys some models use
                if all(k in r_ for k in ("x1", "y1", "x2", "y2")): b = [r_["x1"], r_["y1"], r_["x2"], r_["y2"]]
                elif all(k in r_ for k in ("x", "y", "width", "height")):
                    x, y = float(r_["x"]), float(r_["y"]); b = [x, y, x + float(r_["width"]), y + float(r_["height"])]
            v = [float(q) for q in b[:4]]
            if len(v) == 4: out.append((v, r_ if isinstance(r_, dict) else {}))     # answers with fewer than 4 numbers are skipped
        except Exception: pass
    return out


def b678(name, task, npages):
    """B6 symbols, B7 pipe lines, B8 text lines with boxes, from the model on 640 px tiles of the page (larger tiles gave
    one box for the whole tile with both Qwen models); the grounding prompt of Qwen-VL. Pipe segments are asked as boxes:
    a box wider than tall is a horizontal segment through its middle, else a vertical one."""
    mode = coord_mode(name); T = int(os.environ.get("VLM_TILE", 640))
    prompt = {
        "b6": "Locate every symbol in this piping and instrumentation diagram (valves, check valves, pumps, tanks, heat exchangers, instruments, reducers, flanges and other equipment symbols; not text and not lines), output the bbox coordinates in JSON format.",
        "b7": "Locate every straight segment of pipe line in this piping and instrumentation diagram (solid horizontal or vertical lines that carry the process fluid; not dashed signal lines, not the drawing border, not text), output the bbox coordinates of each segment in JSON format.",
        "b8": 'Locate every line of text in this piping and instrumentation diagram (labels, tags, notes, vertical text too) and read it, output the bbox coordinates and the text in JSON format: [{"bbox_2d": [x1, y1, x2, y2], "text": "..."}]'}[task]
    if "Qwen" not in name: prompt += f" The coordinates are {COORD_TEXT[mode]}."     # models without Qwen's grounding format
    out = os.path.join(R, task, tag(name)); os.makedirs(out, exist_ok=True); fo = f"{out}/pred.json"
    preds = json.load(open(fo)) if os.path.exists(fo) else {"pages": {}}
    for n in SP["B_test"][:npages]:
        g = Image.open(f"{cfg.IMG}/{n}.png").convert("RGB"); W, H = g.size; items = []
        for k, (x, y, w, h) in enumerate(page_tiles(W, H, T)):
            im = tile_image(g, x, y, w, h, mode)
            if np.asarray(im.convert("L")).min() > 200: continue          # blank tile
            for b, it in grounded(run(name, task, short(n), k, [im], prompt, "items", 2048)):
                b = to_page(b, x, y, w, h, im, mode); b = [min(b[0], b[2]), min(b[1], b[3]), max(b[0], b[2]), max(b[1], b[3])]
                if b[2] - b[0] >= w * 0.9 and b[3] - b[1] >= h * 0.9: continue    # a box of the whole tile
                if task == "b6": items.append([round(v, 1) for v in b])
                elif task == "b7":
                    if b[2] - b[0] >= b[3] - b[1]: items.append([round(b[0], 1), round((b[1] + b[3]) / 2, 1), round(b[2], 1), round((b[1] + b[3]) / 2, 1)])
                    else: items.append([round((b[0] + b[2]) / 2, 1), round(b[1], 1), round((b[0] + b[2]) / 2, 1), round(b[3], 1)])
                else: items.append({"box": [round(v, 1) for v in b], "text": str(it.get("text", "")), "rot": "cw" if b[3] - b[1] > 1.5 * (b[2] - b[0]) else "0"})
        if task == "b6":                                     # duplicates from the tile overlaps: keep one box (IoU >= 0.5)
            keep = []
            for b in items:
                if b[2] - b[0] < 2 or b[3] - b[1] < 2: continue
                def iou(a, q):
                    ix, iy = min(a[2], q[2]) - max(a[0], q[0]), min(a[3], q[3]) - max(a[1], q[1])
                    if ix <= 0 or iy <= 0: return 0.0
                    return ix * iy / ((a[2] - a[0]) * (a[3] - a[1]) + (q[2] - q[0]) * (q[3] - q[1]) - ix * iy)
                if all(iou(b, q) < 0.5 for q in keep): keep.append(b)
            preds["pages"][short(n)] = [b + [1.0] for b in keep]
        elif task == "b7": preds["pages"][short(n)] = {"solid": items, "dashed": []}
        else: preds["pages"][short(n)] = {"items": items}
        json.dump(preds, open(fo, "w")); print(task.upper(), short(n), len(items), flush=True)
    if task in ("b7", "b8"):                                 # one file per page for eval/score.py lines / text
        d = f"{out}/pages"; os.makedirs(d, exist_ok=True)
        for k, v in preds["pages"].items(): json.dump(v, open(f"{d}/pseudo_{k}.json", "w"))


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
    elif a.task in ("b6", "b7", "b8"): b678(a.model, a.task, a.pages)
    elif a.task == "score" and a.which == "b1": score_b1(os.path.join(R, f"b1_{a.setting}", tag(a.model), "pred.json"))
