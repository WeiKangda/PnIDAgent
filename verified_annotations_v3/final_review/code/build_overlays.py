#!/usr/bin/env python3
"""Review overlays for the final review: for every page, three images with their own legend.

  <NN>_<slug>_1_symbols.jpg      every symbol box with its class, actuator, normal position and lock
  <NN>_<slug>_2_pipes.jpg        every pipe line segment (solid / dashed) and its two ends
  <NN>_<slug>_3_connections.jpg  the connections: pipe runs between connection points, joints, crossings

usage: build_overlays.py <verified_annotations_v3> <final_review dir> [page name ...]
Also writes <final_review>/code/pages.json (the page list with counts), used by build_workbook.py.
Reads code/prechecked.csv and code/added.csv from precheck.py: yellow = in the workbook; a change decided beforehand
shows its new value.
"""
import csv, json, os, re, sys
from collections import defaultdict
from PIL import Image, ImageDraw, ImageFont

V3, OUT = sys.argv[1], sys.argv[2]
ONLY = set(sys.argv[3:])
FD = '/System/Library/Fonts/Supplemental/'
def F(name, size): return ImageFont.truetype(FD + name, max(8, int(round(size))))

GROUP = {'valve': (25, 100, 205), 'equipment': (214, 72, 10), 'instrument': (34, 139, 58),
         'electrical': (140, 45, 165), 'other': (20, 22, 26)}
SOLID, DASHED = (25, 110, 220), (235, 100, 0)
LINKC = [(31, 119, 180), (230, 85, 13), (44, 160, 44), (214, 39, 40), (148, 103, 189), (140, 86, 75),
         (227, 119, 194), (23, 170, 190), (170, 160, 20)]
INK, MUTED, GREY, RED, PURPLE = (20, 22, 26), (88, 94, 102), (120, 126, 134), (200, 30, 45), (112, 60, 230)
DB = 'pseudo_AFW_(DAVIS-BESSE) AFW system Reliability Analysis_Final Report_'
SPECIAL = [(DB + 'p1', 1190, 1378), (DB + 'p3', 1259, 1431), (DB + 'p5', 1272, 882), (DB + 'p5', 1270, 1104),
           (DB + 'p8', 1184, 1374), (DB + 'p9', 2257, 1258), (DB + 'p9', 2484, 1260)]


def display(name):
    s = name[7:] if name.startswith('pseudo_') else name
    s = s.replace('AFW_(DAVIS-BESSE) AFW system Reliability Analysis_Final Report', 'AFW Davis-Besse reliability report')
    s = s.replace('AFW_(San Onofre) AFW Design Review and Reliability Evaluation', 'AFW San Onofre design review')
    s = s.replace('AFW_0520_R325C_CE Technology Cross Training R325C_Chapter 11.5 Auxiliary Feedwat', 'AFW CE training manual 11.5')
    s = re.sub(r'_NUREG-CR-4550 Vol\.3 Part1 Analysis of Core Damage F.*?(?=_p\d$|$)', ' NUREG-CR-4550 Surry', s)
    s = s.replace('_GE-Hitachi ABWR Design Control Document Tier 1', ' (ABWR)').replace('(Davis -Besse)', '(Davis-Besse)')
    return re.sub(r'\s+', ' ', s.replace('_', ' ')).strip()


def slug(name): return re.sub(r'[^A-Za-z0-9]+', '_', display(name)).strip('_')


def background(path, k=0.55):
    g = Image.open(path).convert('L')
    return g.point([int(255 - (255 - v) * k) for v in range(256)]).convert('RGB')


def swatch(d, kind, col, x, y, w, s):
    h = 22 * s; t = max(2, int(3.5 * s)); cy = y + h / 2
    if kind == 'box': d.rectangle([x, y, x + h * 1.3, y + h], outline=col, width=t)
    elif kind == 'fill': d.rectangle([x, y, x + h * 1.3, y + h], fill=(255, 224, 102), outline=GREY, width=max(1, t // 2))
    elif kind == 'grey': d.rectangle([x, y, x + h * 1.3, y + h], fill=(222, 226, 230), outline=GREY, width=max(1, t // 2))
    elif kind == 'line': d.line([(x, cy), (x + w, cy)], fill=col, width=int(6 * s))
    elif kind == 'dash':
        for a in range(0, int(w), int(16 * s)): d.line([(x + a, cy), (x + min(w, a + 10 * s), cy)], fill=col, width=int(6 * s))
    elif kind == 'dot': r = 8 * s; d.ellipse([x + 10 * s - r, cy - r, x + 10 * s + r, cy + r], fill=col, outline='white', width=max(1, int(2 * s)))
    elif kind == 'ring': r = 11 * s; d.ellipse([x + 12 * s - r, cy - r, x + 12 * s + r, cy + r], outline=col, width=t)
    elif kind == 'ring2':
        for r in (9 * s, 15 * s): d.ellipse([x + 16 * s - r, cy - r, x + 16 * s + r, cy + r], outline=col, width=t)
    elif kind == 'multi':
        for i, c in enumerate(LINKC[:4]): d.line([(x + i * w / 4, cy), (x + (i + 1) * w / 4 - 2 * s, cy)], fill=c, width=int(6 * s))


def compose(bg, s, title, sub, items):
    """White band on top with the title, a subtitle and the legend; returns (canvas, band height)."""
    W = bg.width; pad = 26 * s; sw = 50 * s; lh = 40 * s
    fT, fS, fL = F('Arial Bold.ttf', 40 * s), F('Arial.ttf', 28 * s), F('Arial.ttf', 27 * s)
    rows, x = [[]], pad
    for it in items:
        iw = sw + 12 * s + fL.getlength(it[2])
        if x + iw > W - pad and rows[-1]: rows.append([]); x = pad
        rows[-1].append((x, it)); x += iw + 40 * s
    band = int(pad + 50 * s + 44 * s + len(rows) * lh + pad * 0.5)
    cv = Image.new('RGB', (W, bg.height + band), 'white'); cv.paste(bg, (0, band))
    d = ImageDraw.Draw(cv)
    d.text((pad, pad), title, font=fT, fill=INK)
    d.text((pad, pad + 52 * s), sub, font=fS, fill=MUTED)
    y = pad + 52 * s + 46 * s
    for row in rows:
        for x, (kind, col, text) in row:
            swatch(d, kind, col, x, y + 3 * s, sw, s)
            d.text((x + sw + 12 * s, y), text, font=fL, fill=INK)
        y += lh
    d.line([(0, band - 1), (W, band - 1)], fill=(190, 196, 204), width=max(1, int(2 * s)))
    return cv, band


def ov(a, b):
    w = min(a[2], b[2]) - max(a[0], b[0]); h = min(a[3], b[3]) - max(a[1], b[1])
    return w * h if w > 0 and h > 0 else 0.0


def place_labels(boxes, sizes, W, H, soft, s):
    """Greedy placement of one label per box: next to the box when it fits, else further out with a leader line."""
    n = len(boxes); gap = 6 * s; out = [None] * n; rects = []
    cx = [(b[0] + b[2]) / 2 for b in boxes]; cy = [(b[1] + b[3]) / 2 for b in boxes]; R = 320 * s
    crowd = [sum(1 for j in range(n) if j != i and abs(cx[j] - cx[i]) < R and abs(cy[j] - cy[i]) < R) for i in range(n)]
    for i in sorted(range(n), key=lambda i: (-crowd[i], cx[i])):
        x0, y0, x1, y1 = boxes[i]; w, h = sizes[i]; mx, my = cx[i], cy[i]; best = None
        for k, g in enumerate((gap, gap * 7, gap * 16)):
            p = 5 * k
            for lx, ly, pen in ((mx - w / 2, y0 - g - h, p), (mx - w / 2, y1 + g, p + .5), (x1 + g, my - h / 2, p + 1),
                                (x0 - g - w, my - h / 2, p + 1), (x0, y0 - g - h, p + 1.5), (x1 - w, y0 - g - h, p + 1.5),
                                (x0, y1 + g, p + 2), (x1 - w, y1 + g, p + 2)):
                r = (lx, ly, lx + w, ly + h)
                if r[0] < 2 or r[1] < 2 or r[2] > W - 2 or r[3] > H - 2: continue
                A = w * h; c = pen
                c += sum(1000 * ov(r, q) / A for q in rects if q[2] > r[0] and q[0] < r[2] and q[3] > r[1] and q[1] < r[3])
                c += sum(60 * ov(r, b) / A for j, b in enumerate(boxes) if j != i and b[2] > r[0] and b[0] < r[2] and b[3] > r[1] and b[1] < r[3])
                c += sum(4 * ov(r, t) / A for t in soft if t[2] > r[0] and t[0] < r[2] and t[3] > r[1] and t[1] < r[3])
                if best is None or c < best[0]: best = (c, r, k > 0)
        if best is None:
            lx = min(max(2, mx - w / 2), W - w - 2); ly = min(max(2, y0 - gap - h), H - h - 2); best = (0, (lx, ly, lx + w, ly + h), False)
        out[i] = best; rects.append(best[1])
    return out


def dashed(d, a, b, col, width, on, off):
    (x1, y1), (x2, y2) = a, b; L = ((x2 - x1) ** 2 + (y2 - y1) ** 2) ** .5
    if L == 0: return
    ux, uy = (x2 - x1) / L, (y2 - y1) / L; t = 0.0
    while t < L:
        e = min(L, t + on); d.line([(x1 + ux * t, y1 + uy * t), (x1 + ux * e, y1 + uy * e)], fill=col, width=width); t = e + off


def main():
    groups = {r['class']: r['group'] for r in csv.DictReader(open(f'{V3}/symbol_classes/classes.csv'))}
    rows = defaultdict(list)
    for r in csv.DictReader(open(f'{V3}/symbol_classes/symbol_classes.csv')): rows[r['page']].append(r)
    pages = sorted(os.path.basename(p)[:-4] for p in os.listdir(f'{V3}/topology_verified/images') if p.endswith('.png'))
    os.makedirs(f'{OUT}/pages', exist_ok=True); os.makedirs(f'{OUT}/code', exist_ok=True)
    pf, af = f'{OUT}/code/prechecked.csv', f'{OUT}/code/added.csv'
    prows = list(csv.DictReader(open(pf))) if os.path.exists(pf) else []
    pre = {(r['sheet'], r['page'], r['box_id']) for r in prows}
    # decided beforehand to change (e.g. 'change: closed'): the labels show the new value
    new_pos = {(r['page'], r['box_id']): r['decision'][8:] for r in prows if r['decision'].startswith('change: ')}
    add = {(r['page'], r['box_id']) for r in csv.DictReader(open(af))} if os.path.exists(af) else set()
    inwb = lambda r: (r['page'], r['box_id']) in add or any((t, r['page'], r['box_id']) not in pre for t in r['review'].split(';') if t)
    listing = []
    for nn, page in enumerate(pages, 1):
        stem = f'{nn:02d}_{slug(page)}'
        syms = sorted(rows[page], key=lambda r: int(r['box_id']))
        lines = json.load(open(f'{V3}/experiments/gt_lines/{page}.json'))
        topo = json.load(open(f'{V3}/topology_verified/{page}.json'))
        texts = json.load(open(f'{V3}/text/{page}.json'))['items']
        pairs = sum(len(v) for v in topo['neighbors'].values()) // 2
        crossings = topo.get('crossings') or []
        special = [(k + 1, x, y) for k, (p, x, y) in enumerate(SPECIAL) if p == page]
        info = dict(nn=nn, page=page, display=display(page), stem=stem, symbols=len(syms),
                    solid=len(lines.get('solid', [])), dashed=len(lines.get('dashed', [])), text=len(texts), pairs=pairs,
                    in_workbook=sum(1 for r in syms if inwb(r)), crossings_not_joined=sum(1 for c in crossings if not c['connected']),
                    special=[f'X{k}' for k, _, _ in special])
        listing.append(info)
        if ONLY and page not in ONLY: continue
        img = f'{V3}/topology_verified/images/{page}.png'
        bg = background(img); W, H = bg.size; s = max(W, H) / 3300
        boxes = [[float(r[k]) for k in ('x0', 'y0', 'x1', 'y1')] for r in syms]
        tboxes = [t['box'] for t in texts]
        th = sorted((b[3] - b[1]) if t.get('rot', '0') in ('0', '180') else (b[2] - b[0]) for t in texts for b in [t['box']])
        lab = min(30.0, max(17.0, 1.25 * (th[len(th) // 2] if th else 22)))

        # ---------- 1: symbols and classes ----------
        items = [('box', GROUP[g], g) for g in ('valve', 'equipment', 'instrument', 'electrical', 'other')]
        items += [('fill', None, 'in the workbook: decide there'),
                  ('text', None, 'label: number CLASS/ACTUATOR; NC = normally closed; LO / LC = locked open / closed')]
        cv, dy = compose(bg, s, f'{nn:02d}  {display(page)}  ·  symbols and classes',
                         f'{len(syms)} symbols, {info["in_workbook"]} of them in the workbook (yellow). '
                         'No actuator in a label: none drawn, or the class has none.', items)
        layer = Image.new('RGBA', cv.size, (0, 0, 0, 0)); dl = ImageDraw.Draw(layer)
        for r, b in zip(syms, boxes):
            if inwb(r): dl.rectangle([b[0], b[1] + dy, b[2], b[3] + dy], fill=(255, 214, 0, 95))
        cv = Image.alpha_composite(cv.convert('RGBA'), layer).convert('RGB'); d = ImageDraw.Draw(cv)
        fl = F('Arial Narrow Bold.ttf', lab); px, py = .28 * lab, .14 * lab
        labels = []
        for r in syms:
            t = f"{r['box_id']} {r['class']}"
            if r['actuator'] not in ('NONE', '-', ''): t += '/' + r['actuator']
            pos = new_pos.get((r['page'], r['box_id']), r['normal_position'])
            if pos == 'closed': t += ' NC'
            elif pos in ('unknown', 'not shown'): t += ' NO/NC?'
            if r['locked']: t += ' ' + r['locked']
            labels.append(t)
        sizes = [(fl.getlength(t) + 2 * px, lab * 1.15 + 2 * py) for t in labels]
        places = place_labels(boxes, sizes, W, H, tboxes, lab / 24)
        cols = [GROUP.get(groups.get(r['class'], 'other'), INK) for r in syms]
        for b, col in zip(boxes, cols): d.rectangle([b[0], b[1] + dy, b[2], b[3] + dy], outline=col, width=max(2, int(4 * s)))
        for b, col, (cost, q, far) in zip(boxes, cols, places):
            if far:
                bx = min(max((q[0] + q[2]) / 2, b[0]), b[2]); by = min(max((q[1] + q[3]) / 2, b[1]), b[3])
                lx = min(max(bx, q[0]), q[2]); ly = min(max(by, q[1]), q[3])
                d.line([(bx, by + dy), (lx, ly + dy)], fill=col, width=max(1, int(2 * s)))
        for t, col, (cost, q, far) in zip(labels, cols, places):
            d.rectangle([q[0], q[1] + dy, q[2], q[3] + dy], fill='white', outline=col, width=max(1, int(2.5 * s)))
            d.text((q[0] + px, q[1] + py + dy), t, font=fl, fill=INK)
        cv.save(f'{OUT}/pages/{stem}_1_symbols.jpg', quality=80, optimize=True)

        # ---------- 2: pipe lines ----------
        items = [('line', SOLID, f'solid pipe ({info["solid"]})'), ('dash', DASHED, f'dashed pipe ({info["dashed"]})'),
                 ('dot', INK, 'segment end'), ('grey', None, 'symbol box, with its number')]
        cv, dy = compose(bg, s, f'{nn:02d}  {display(page)}  ·  pipe lines',
                         f'{info["solid"] + info["dashed"]} straight segments. A pipe stops at a symbol box and never runs through it.', items)
        layer = Image.new('RGBA', cv.size, (0, 0, 0, 0)); dl = ImageDraw.Draw(layer)
        for b in boxes: dl.rectangle([b[0], b[1] + dy, b[2], b[3] + dy], fill=(206, 212, 218, 150), outline=(120, 126, 134, 255), width=max(1, int(2 * s)))
        cv = Image.alpha_composite(cv.convert('RGBA'), layer).convert('RGB'); d = ImageDraw.Draw(cv)
        w = max(2, int(5 * s)); ends = {}
        for x1, y1, x2, y2 in lines.get('solid', []):
            d.line([(x1, y1 + dy), (x2, y2 + dy)], fill=SOLID, width=w); ends[(round(x1 / 4), round(y1 / 4))] = (x1, y1); ends[(round(x2 / 4), round(y2 / 4))] = (x2, y2)
        for x1, y1, x2, y2 in lines.get('dashed', []):
            dashed(d, (x1, y1 + dy), (x2, y2 + dy), DASHED, w, 18 * s, 11 * s); ends[(round(x1 / 4), round(y1 / 4))] = (x1, y1); ends[(round(x2 / 4), round(y2 / 4))] = (x2, y2)
        rr = 5.5 * s
        for x, y in ends.values(): d.ellipse([x - rr, y + dy - rr, x + rr, y + dy + rr], fill=INK, outline='white', width=max(1, int(1.5 * s)))
        fi = F('Arial Bold.ttf', .85 * lab)
        for r, b in zip(syms, boxes): d.text((b[0] + 3 * s, b[1] + dy + 2 * s), r['box_id'], font=fi, fill=(60, 64, 70), stroke_width=max(1, int(2 * s)), stroke_fill='white')
        cv.save(f'{OUT}/pages/{stem}_2_pipes.jpg', quality=80, optimize=True)

        # ---------- 3: connections ----------
        items = [('multi', None, 'one pipe run between two connection points (colours only tell runs apart)'),
                 ('dot', INK, 'joint: the pipes join'), ('ring', RED, 'crossing, not joined')]
        if special: items.append(('ring2', PURPLE, 'X: crossing without a dot, to decide in the workbook'))
        items.append(('box', GREY, 'symbol, with its number'))
        cv, dy = compose(bg, s, f'{nn:02d}  {display(page)}  ·  connections',
                         f'{pairs} connected symbol pairs. Each run ends at a symbol or a joint; check that the runs join where the pipes join.', items)
        d = ImageDraw.Draw(cv)
        links = [l for l in topo['links'] if l['source'] != l['target']]
        by_node = defaultdict(list)
        for i, l in enumerate(links): by_node[str(l['source'])].append(i); by_node[str(l['target'])].append(i)
        adj = [set() for _ in links]
        for lst in by_node.values():
            for i in lst: adj[i].update(j for j in lst if j != i)
        color, used = [-1] * len(links), [0] * len(LINKC)
        for i in sorted(range(len(links)), key=lambda i: -len(adj[i])):
            taken = {color[j] for j in adj[i] if color[j] >= 0}
            c = next((c for c in sorted(range(len(LINKC)), key=lambda c: used[c]) if c not in taken), i % len(LINKC))
            color[i] = c; used[c] += 1
        for b in boxes: d.rectangle([b[0], b[1] + dy, b[2], b[3] + dy], outline=(90, 96, 104), width=max(2, int(3 * s)))
        lw = max(2, int(6 * s))
        for l, c in zip(links, color):
            for x1, y1, x2, y2 in l['path']: d.line([(x1, y1 + dy), (x2, y2 + dy)], fill=LINKC[c], width=lw)
        rj = 8.5 * s
        for j in topo['junctions']:
            x, y = j['xy']; d.ellipse([x - rj, y + dy - rj, x + rj, y + dy + rj], fill=INK, outline='white', width=max(1, int(2 * s)))
        for c in crossings:
            x, y = c['x'], c['y']
            if c['connected']: d.ellipse([x - rj, y + dy - rj, x + rj, y + dy + rj], fill=INK, outline='white', width=max(1, int(2 * s)))
            else: rc = 13 * s; d.ellipse([x - rc, y + dy - rc, x + rc, y + dy + rc], outline=RED, width=max(2, int(3.5 * s)))
        fx = F('Arial Bold.ttf', 30 * s)
        for k, x, y in special:
            for rc in (20 * s, 30 * s): d.ellipse([x - rc, y + dy - rc, x + rc, y + dy + rc], outline=PURPLE, width=max(2, int(4 * s)))
            d.text((x + 34 * s, y + dy - 44 * s), f'X{k}', font=fx, fill=PURPLE, stroke_width=max(1, int(3 * s)), stroke_fill='white')
        for r, b in zip(syms, boxes): d.text((b[0] + 3 * s, b[1] + dy + 2 * s), r['box_id'], font=fi, fill=INK, stroke_width=max(1, int(2 * s)), stroke_fill='white')
        cv.save(f'{OUT}/pages/{stem}_3_connections.jpg', quality=80, optimize=True)
        print(f'{stem}: {len(syms)} symbols, far labels {sum(1 for p in places if p[2])}, label clashes {sum(1 for p in places if p[0] >= 1000 * 0.05)}', flush=True)
    json.dump(listing, open(f'{OUT}/code/pages.json', 'w'), indent=1)


if __name__ == '__main__':
    main()
