#!/usr/bin/env python3
"""Build the review workbook, the context images it links to, and pages.md.

usage: build_workbook.py <verified_annotations_v3> <final_review dir>
Needs <final_review>/code/pages.json from build_overlays.py, and code/prechecked.csv and code/added.csv from precheck.py.
Checks the result and stops on any error.
"""
import csv, io, json, os, sys, tempfile
from urllib.parse import quote
from PIL import Image, ImageDraw, ImageFont
from openpyxl import Workbook, load_workbook
from openpyxl.drawing.image import Image as XLImage
from openpyxl.styles import Alignment, Font, PatternFill, Border, Side
from openpyxl.worksheet.datavalidation import DataValidation

V3, OUT = sys.argv[1], sys.argv[2]
RAW = 'https://raw.githubusercontent.com/WeiKangda/PnIDAgent/symbol-classes-v3/verified_annotations_v3/'
FD = '/System/Library/Fonts/Supplemental/'
SHEETS = [  # sheet, rows' review tag, what to decide, correction columns
    ('fan_or_pump', 'Fans and pumps can share the same round symbol on HVAC drawings. Is it a fan? If not, give the pump class.',
     [('correct class', 'class')]),
    ('normal_position', 'Valves whose body is shaded (dotted or grey), not solid black or hollow: is the valve normally open '
     'or normally closed? "normal position" is its label now. (We decided the solid black valves ourselves: normally closed.)',
     [('correct position', 'position')]),
    ('auto_split', 'The pump class of these symbols comes only from a match to a legend symbol. Is the class right?',
     [('correct class', 'class')]),
    ('other', 'Symbols that fit no class (class OTHER). Give a class where one fits, or keep OTHER.',
     [('correct class', 'class')]),
    ('uncertain', 'The annotators were not sure of these. Are the class and the actuator right?',
     [('correct class', 'class'), ('correct actuator', 'actuator')]),
]
DB = 'pseudo_AFW_(DAVIS-BESSE) AFW system Reliability Analysis_Final Report_'
CROSSINGS = [('X1', DB + 'p1', 1190, 1378, 'p1_1190_1378.png'), ('X2', DB + 'p3', 1259, 1431, 'p3_1259_1431.png'),
             ('X3', DB + 'p5', 1272, 882, 'p5_1272_882.png'), ('X4', DB + 'p5', 1270, 1104, 'p5_1270_1104.png'),
             ('X5', DB + 'p8', 1184, 1374, 'p8_1184_1374.png'), ('X6', DB + 'p9', 2257, 1258, 'p9_2257_1258.png'),
             ('X7', DB + 'p9', 2484, 1260, 'p9_2484_1260.png')]
HINTS = {(DB + 'p5', '22'): 'The same valve, FW-423, is AIR on report p9 (symbol 36).'}
ACTUATORS = ['NONE', 'MOTOR', 'AIR', 'SOLENOID', 'HYDRAULIC', 'EH', 'UNSPEC', 'TURBINE', 'DIESEL', '-']
POSITIONS = ['closed', 'open', 'not shown']

YELLOW = PatternFill('solid', fgColor='FFF2CC'); HEAD = PatternFill('solid', fgColor='E7EAEE')
THIN = Border(bottom=Side(style='thin', color='D0D5DB'))
WRAP = Alignment(wrap_text=True, vertical='top'); TOP = Alignment(vertical='top')


def url(path): return RAW + quote(path)


def prechecked():
    pf = f'{OUT}/code/prechecked.csv'
    return {(r['sheet'], r['page'], r['box_id']) for r in csv.DictReader(open(pf))} if os.path.exists(pf) else set()


def added():
    """Boxes with no review tag that we added to a sheet (code/added.csv), with why."""
    pf = f'{OUT}/code/added.csv'
    return {(r['sheet'], r['page'], r['box_id']): r['why'] for r in csv.DictReader(open(pf))} if os.path.exists(pf) else {}


def review_rows(rows):
    """sheet -> the rows it asks about: review tags not decided beforehand, plus the added boxes."""
    pre, add, idx, tag = prechecked(), added(), {(r['page'], r['box_id']): r for r in rows}, {}
    for r in rows:
        for t in filter(None, r['review'].split(';')):
            if (t, r['page'], r['box_id']) not in pre: tag.setdefault(t, []).append(r)
    for (t, page, b) in add:
        if idx[(page, b)] not in tag.get(t, []): tag.setdefault(t, []).append(idx[(page, b)])
    return tag


def load():
    pages = json.load(open(f'{OUT}/code/pages.json'))
    by_page = {p['page']: p for p in pages}
    rows = list(csv.DictReader(open(f'{V3}/symbol_classes/symbol_classes.csv')))
    classes = list(csv.DictReader(open(f'{V3}/symbol_classes/classes.csv')))
    return pages, by_page, rows, classes


_img = {}
def page_image(page):
    if page not in _img:
        _img.clear(); _img[page] = Image.open(f'{V3}/topology_verified/images/{page}.png').convert('RGB')
    return _img[page]


def crop_small(page, b, mark='box'):
    """The crop shown in the workbook: the symbol and a little around it, red frame = the box."""
    im = page_image(page); x0, y0, x1, y1 = b
    m = max(18, 0.35 * max(x1 - x0, y1 - y0))
    L, T, R, B = max(0, x0 - m), max(0, y0 - m), min(im.width, x1 + m), min(im.height, y1 + m)
    c = im.crop((int(L), int(T), int(R), int(B))).copy(); d = ImageDraw.Draw(c)
    if mark == 'box': d.rectangle([x0 - L - 2, y0 - T - 2, x1 - L + 2, y1 - T + 2], outline=(220, 30, 30), width=3)
    else:
        cx, cy, r = (x0 + x1) / 2 - L, (y0 + y1) / 2 - T, (x1 - x0) / 4
        d.ellipse([cx - r, cy - r, cx + r, cy + r], outline=(220, 30, 30), width=4)
    c.thumbnail((230, 120)); b = io.BytesIO(); c.save(b, 'PNG'); b.seek(0)
    return b, c.size


def crop_context(page, b, caption, path):
    """The larger image the 'open' link shows: the symbol in its surroundings, with a caption."""
    im = page_image(page); x0, y0, x1, y1 = b
    cx, cy = (x0 + x1) / 2, (y0 + y1) / 2; w = max(760, 5 * (x1 - x0), 4 * (y1 - y0)); h = w * 0.66
    L, T = max(0, min(im.width - w, cx - w / 2)), max(0, min(im.height - h, cy - h / 2))
    c = im.crop((int(L), int(T), int(min(im.width, L + w)), int(min(im.height, T + h)))).copy(); d = ImageDraw.Draw(c)
    d.rectangle([x0 - L - 5, y0 - T - 5, x1 - L + 5, y1 - T + 5], outline=(220, 30, 30), width=5)
    c.thumbnail((900, 900))
    cv = Image.new('RGB', (c.width, c.height + 64), 'white'); cv.paste(c, (0, 64)); d = ImageDraw.Draw(cv)
    for k, t in enumerate(caption): d.text((10, 8 + 27 * k), t, font=ImageFont.truetype(FD + ('Arial Bold.ttf' if k else 'Arial.ttf'), 20), fill=(20, 22, 26))
    cv.save(path, quality=80, optimize=True)


def header(ws, row, names, widths):
    for i, (n, w) in enumerate(zip(names, widths), 1):
        c = ws.cell(row, i, n); c.font = Font(bold=True); c.fill = HEAD; c.alignment = WRAP; c.border = THIN
        ws.column_dimensions[c.column_letter].width = w


def intro(ws, text, ncols):
    ws.cell(1, 1, text).font = Font(bold=True, size=12); ws.cell(1, 1).alignment = WRAP
    ws.merge_cells(start_row=1, start_column=1, end_row=1, end_column=ncols); ws.row_dimensions[1].height = 36


def link(cell, target, text='open'):
    cell.value = text; cell.hyperlink = target; cell.style = 'Hyperlink'; cell.alignment = TOP


def main():
    pages, by_page, rows, classes = load()
    os.makedirs(f'{OUT}/boxes', exist_ok=True)
    tag, pre, add = review_rows(rows), prechecked(), added()
    order = {p['page']: p['nn'] for p in pages}
    wb = Workbook(); ws0 = wb.active; ws0.title = 'README'
    nclass = len(classes)
    dv_lists = {'decision': '"ok,change"', 'position': '"' + ','.join(POSITIONS) + '"',
                'actuator': '"' + ','.join(ACTUATORS) + '"', 'class': f'classes!$A$2:$A${nclass + 1}'}
    written = {}
    for sheet, task, corr in SHEETS:
        items = sorted(tag.get(sheet, []), key=lambda r: (order[r['page']], int(r['box_id'])))
        if not items: continue
        ws = wb.create_sheet(sheet)
        names = ['symbol', 'larger', 'page no.', 'page', 'symbol no.', 'class', 'actuator', 'normal position', 'lock',
                 'why this class', 'why this position', 'legend symbol it matched', 'note', 'decision: ok or change'] + \
                [c[0] for c in corr] + ['comment']
        widths = [33, 8, 7, 26, 8, 20, 11, 11, 6, 16, 16, 26, 34, 12] + [18] * len(corr) + [30]
        intro(ws, f'{task}  In the yellow columns: ok, or change and the right value.', len(names)); header(ws, 2, names, widths)
        ws.freeze_panes = 'C3'
        first_in, last = 14, len(names)
        for i, r in enumerate(items):
            row = 3 + i; p = by_page[r['page']]; b = [float(r[k]) for k in ('x0', 'y0', 'x1', 'y1')]
            img, (iw, ih) = crop_small(r['page'], b)
            xi = XLImage(img); xi.width, xi.height = iw, ih; ws.add_image(xi, f'A{row}')
            ctx = f'boxes/{p["nn"]:02d}_{r["box_id"]}.jpg'
            if not os.path.exists(f'{OUT}/{ctx}'):
                lab = r['class'] + ('/' + r['actuator'] if r['actuator'] not in ('NONE', '-', '') else '')
                pos = {'closed': ', normally closed', 'open': ', normally open', 'unknown': ', position unknown', 'not shown': ', position not shown'}.get(r['normal_position'], '')
                crop_context(r['page'], b, [f'Page {p["nn"]:02d}  {p["display"]}', f'Symbol {r["box_id"]}: {lab}{pos}'], f'{OUT}/{ctx}')
            link(ws.cell(row, 2), url(f'final_review/{ctx}'))
            other = [t for t in r['review'].split(';') if t and t != sheet and (t, r['page'], r['box_id']) not in pre]
            note = r['note'] + (f'  [Also in sheet {", ".join(other)}.]' if other else '')
            if (r['page'], r['box_id']) in HINTS: note += '  [' + HINTS[(r['page'], r['box_id'])] + ']'
            if (sheet, r['page'], r['box_id']) in add: note += '  [' + add[(sheet, r['page'], r['box_id'])] + ']'
            vals = [p['nn'], p['display'], int(r['box_id']), r['class'], r['actuator'], r['normal_position'], r['locked'],
                    r['class_evidence'], r['position_evidence'], r['legend_entry'], note.strip()]
            for j, v in enumerate(vals, 3):
                c = ws.cell(row, j, v); c.alignment = WRAP
            for j in range(first_in, last + 1): ws.cell(row, j).fill = YELLOW
            ws.row_dimensions[row].height = max(ih * 0.75 + 6, 48)
            written[(sheet, r['page'], r['box_id'])] = r
        n = len(items); end = 2 + n
        for col, kind in [(first_in, 'decision')] + [(first_in + 1 + k, c[1]) for k, c in enumerate(corr)]:
            dv = DataValidation(type='list', formula1=dv_lists[kind], allow_blank=True, showErrorMessage=True,
                                errorTitle='Not in the list', error='Pick a value from the list.')
            ws.add_data_validation(dv); L = ws.cell(3, col).column_letter; dv.add(f'{L}3:{L}{end}')

    # crossings
    ws = wb.create_sheet('crossings')
    names = ['crossing', 'larger', 'on the page', 'id', 'page no.', 'page', 'position (x, y)', 'now', 'decision', 'why']
    intro(ws, 'Seven places where two pipes cross with no dot. This drawing marks crossings that do not connect with a hop, '
              'so these seven are now taken as connected. Are the two pipes connected? Decide from what the system does.', len(names))
    header(ws, 2, names, [33, 8, 10, 6, 7, 30, 13, 11, 15, 40]); ws.freeze_panes = 'C3'
    for i, (cid, page, x, y, f) in enumerate(CROSSINGS):
        row = 3 + i; p = by_page[page]
        img, (iw, ih) = crop_small(page, [x - 60, y - 60, x + 60, y + 60], mark='ring')
        xi = XLImage(img); xi.width, xi.height = iw, ih; ws.add_image(xi, f'A{row}')
        assert os.path.exists(f'{V3}/experiments/review/crossings/{f}'), f
        link(ws.cell(row, 2), url(f'experiments/review/crossings/{f}'))
        link(ws.cell(row, 3), url(f'final_review/pages/{p["stem"]}_3_connections.jpg'), 'page image')
        for j, v in enumerate([cid, p['nn'], p['display'], f'{x}, {y}', 'connected'], 4): ws.cell(row, j, v).alignment = WRAP
        for j in (9, 10): ws.cell(row, j).fill = YELLOW
        ws.row_dimensions[row].height = max(ih * 0.75 + 6, 48)
    dv = DataValidation(type='list', formula1='"connected,not connected"', allow_blank=True, showErrorMessage=True)
    ws.add_data_validation(dv); dv.add(f'I3:I{2 + len(CROSSINGS)}')

    # pages
    ws = wb.create_sheet('pages')
    names = ['page no.', 'page', 'symbols', 'pipe segments', 'text lines', 'connected pairs',
             'symbols and classes', 'pipes', 'connections', 'text',
             'symbols and classes', 'pipes', 'connections', 'text', 'what is wrong (symbol no. or text, and what)']
    intro(ws, 'Look over the four images of every page. Mark each ok or problem; describe problems in the last column. '
              'Symbols with a yellow fill are in the sheets before; decide them there.', len(names))
    header(ws, 2, names, [7, 36, 8, 8, 8, 9, 11, 8, 11, 8, 11, 9, 11, 9, 50]); ws.freeze_panes = 'C3'
    ws.cell(2, 7).value = 'image: symbols and classes'; ws.cell(2, 11).value = 'check: symbols and classes'
    for k, n in ((8, 'pipes'), (9, 'connections'), (10, 'text')):
        ws.cell(2, k).value = f'image: {n}'; ws.cell(2, k + 4).value = f'check: {n}'
    for i, p in enumerate(pages):
        row = 3 + i
        for j, v in enumerate([p['nn'], p['display'], p['symbols'], p['solid'] + p['dashed'], p['text'], p['pairs']], 1): ws.cell(row, j, v).alignment = TOP
        link(ws.cell(row, 7), url(f'final_review/pages/{p["stem"]}_1_symbols.jpg'))
        link(ws.cell(row, 8), url(f'final_review/pages/{p["stem"]}_2_pipes.jpg'))
        link(ws.cell(row, 9), url(f'final_review/pages/{p["stem"]}_3_connections.jpg'))
        link(ws.cell(row, 10), url(f'topology_verified/overlays/{p["page"]}_text.jpg'))
        for j in range(11, 16): ws.cell(row, j).fill = YELLOW
        ws.cell(row, 15).alignment = WRAP
    dv = DataValidation(type='list', formula1='"ok,problem"', allow_blank=True, showErrorMessage=True)
    ws.add_data_validation(dv); dv.add(f'K3:N{2 + len(pages)}')

    # classes (reference; its first column feeds the class lists)
    ws = wb.create_sheet('classes')
    header(ws, 1, ['class', 'definition', 'group', 'in a PRA model', 'symbols', 'reference image'], [24, 70, 12, 10, 9, 12])
    ws.freeze_panes = 'A2'
    for i, c in enumerate(classes, 2):
        for j, v in enumerate([c['class'], c['definition'], c['group'], c['pra_modeled'], int(c['count'])], 1): ws.cell(i, j, v).alignment = WRAP
        ref = f'symbol_classes/class_reference/{c["class"]}.png'
        if os.path.exists(f'{V3}/{ref}'): link(ws.cell(i, 6), url(ref))

    # README sheet
    present = [s for s, _, _ in SHEETS if s in wb.sheetnames]
    lines = ['Final review of the annotated P&ID pages', '',
             f'Task 1. Sheets {", ".join(present)} and crossings: one row per symbol or crossing.',
             'Look at the crop ("larger" shows it with its surroundings) and fill the yellow columns: ok, or change and the right value.',
             'Task 2. Sheet pages: look over the four images of every page and mark each ok or problem.',
             'The sheet classes lists the 63 classes, each with a reference image.', '',
             'When done, save this file and email it back. Thank you!']
    for i, t in enumerate(lines, 1): ws0.cell(i, 1, t).font = Font(bold=(i == 1), size=13 if i == 1 else 11)
    ws0.column_dimensions['A'].width = 120
    wb.save(f'{OUT}/review.xlsx')

    # pages.md
    md = ['# Page images', '', 'Four images per page; each has its legend at the top. Open one, then zoom in.', '',
          '| No. | Page | Symbols | Images |', '|---:|---|---:|---|']
    for p in pages:
        t = url(f'topology_verified/overlays/{p["page"]}_text.jpg')
        md.append(f'| {p["nn"]:02d} | {p["display"]} | {p["symbols"]} | [symbols and classes](pages/{p["stem"]}_1_symbols.jpg) · '
                  f'[pipes](pages/{p["stem"]}_2_pipes.jpg) · [connections](pages/{p["stem"]}_3_connections.jpg) · [text]({t}) |')
    open(f'{OUT}/pages.md', 'w').write('\n'.join(md) + '\n')
    check(pages, rows, written)


def check(pages, rows, written):
    """Read the saved workbook back and compare it with the data and the files it links to."""
    wb = load_workbook(f'{OUT}/review.xlsx'); errors = []
    idx = {(r['page'], r['box_id']): r for r in rows}
    disp = {p['display']: p['page'] for p in pages}
    pre, tag = prechecked(), review_rows(rows)
    want = {t: len(v) for t, v in tag.items()}
    boxes = set()
    for sheet, _, corr in SHEETS:
        if sheet not in wb.sheetnames:
            if want.get(sheet): errors.append(f'{sheet}: sheet missing, {want[sheet]} rows expected')
            continue
        ws = wb[sheet]; n = 0
        for row in ws.iter_rows(min_row=3, values_only=True):
            if row[2] is None: continue
            n += 1; page = disp[row[3]]; r = idx.get((page, str(row[4])))
            if r is None: errors.append(f'{sheet}: no symbol {row[3]} {row[4]}'); continue
            boxes.add((page, str(row[4])))
            for col, key in ((5, 'class'), (6, 'actuator'), (7, 'normal_position'), (8, 'locked')):
                if (row[col] or '') != r[key]: errors.append(f'{sheet} {row[3]} {row[4]}: {key} {row[col]} != {r[key]}')
        if n != want[sheet]: errors.append(f'{sheet}: {n} rows, the data has {want[sheet]}')
        if len(ws._images) != n: errors.append(f'{sheet}: {len(ws._images)} crops for {n} rows')
        if len(ws.data_validations.dataValidation) != 1 + len(corr): errors.append(f'{sheet}: lists missing')
    expect = {(r['page'], r['box_id']) for v in tag.values() for r in v}
    changed = {(r['page'], r['box_id']) for r in csv.DictReader(open(f'{OUT}/code/prechecked.csv')) if r['decision'].startswith('change')}
    if changed & expect: errors.append(f'{len(changed & expect)} symbols both decided beforehand and asked about')
    if boxes != expect: errors.append(f'{len(boxes)} distinct symbols in the workbook, the data asks about {len(expect)}')
    links = 0
    for ws in wb.worksheets:
        for row in ws.iter_rows():
            for c in row:
                if c.hyperlink is None: continue
                links += 1; target = c.hyperlink.target
                assert target.startswith(RAW), target
                from urllib.parse import unquote
                rel = unquote(target[len(RAW):])
                if not os.path.exists(os.path.join(V3, rel)): errors.append(f'{ws.title}!{c.coordinate}: missing {rel}')
    print(f'checked: {len(boxes)} symbols in {", ".join(f"{s} {want.get(s, 0)}" for s, _, _ in SHEETS)}; {links} links, '
          f'{sum(len(wb[s]._images) for s, _, _ in SHEETS if s in wb.sheetnames) + len(wb["crossings"]._images)} crops; prechecked {len(pre)}')
    if errors:
        print('\n'.join(errors[:40])); sys.exit(1)
    print('workbook OK')


if __name__ == '__main__':
    main()
