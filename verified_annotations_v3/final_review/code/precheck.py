#!/usr/bin/env python3
"""Write code/prechecked.csv (what we decided before the final review, and why) and code/added.csv (valves we
added to the review).

usage: precheck.py <verified_annotations_v3> <final_review dir>

Every valve and damper with a normal position (1630) was looked at by eye, page by page, closed ones next to open ones.
  - solid black body: normally closed, decided here. That covers the valves labeled closed, and 55 valves labeled
    open (SOLID_OPEN), most of them with an LC or NC tag next to them; those become closed.
  - shaded body (dotted, or filled grey) or a body that disagrees with its tag: left to the review. That covers the
    closed valves noted as stippled, the four half-shaded ones (position unknown), and the valves labeled open listed
    in SHADED_OPEN, GREY and CONFLICT, which are added to the sheet normal_position.
  - dampers: a solid square is the APR1400 legend's normally closed damper.
  - three valves on the San Onofre page are drawn hollow and marked L.C.: closed by the mark.
Three-way valves keep their label: their black port is part of the symbol.
fan_or_pump: every box is the fan symbol of the legends, inside an air handling unit, air cleaning unit or cubicle
cooler, or labeled on the drawing as a fan or exhauster. All 48 are fans.
"""
import csv, json, re, sys
V3, OUT = sys.argv[1], sys.argv[2]
DB = 'pseudo_AFW_(DAVIS-BESSE) AFW system Reliability Analysis_Final Report_'
LPI = 'pseudo_LPI-LPR_NUREG-CR-4550 Vol.3 Part1 Analysis of Core Damage Frequency_Surry, Unit '
SANO = 'pseudo_AFW_(San Onofre) AFW Design Review and Reliability Evaluation'
SOLID_OPEN = {  # labeled open, solid black body: normally closed
    DB + 'p5': [27, 31],
    'pseudo_CSS (APR1400)': [43, 44, 46, 49, 50, 51, 57, 58, 59, 60, 61, 62, 65],
    LPI: [8, 35],
    'pseudo_Main Steam System_APR1400': [15, 16, 17, 18],
    'pseudo_SCS2_APR1400': [5, 6, 8, 9, 10, 13, 16, 17, 18, 21, 22, 24, 26, 29, 33, 34, 37, 43, 45, 47, 49, 50, 54, 57],
    'pseudo_SI (APR1400)': [68, 69, 70, 71, 72, 73, 74, 75, 76, 92],
}
SOLID_WHY = {DB + 'p5': 'start-up control valves SP7A and SP7B, closed on report p9 as well',
             'pseudo_Main Steam System_APR1400': 'main steam atmospheric dump valve (MSADV)'}
SHADED_OPEN = {  # labeled open, dotted body
    'pseudo_AFW (Cristal River)_p1': [3, 5, 9, 11],
    'pseudo_AFW (Cristal River)_p2': [11, 32],
    'pseudo_AFW (Davis -Besse)': [10, 14, 20, 21, 30, 31, 38, 39],
    'pseudo_AFW (ST. LUCIE)': [0, 2, 7, 20, 35, 42, 44, 45, 47],
    'pseudo_AFW (South Texas)': [30],
    'pseudo_AFW (Turkey Point)': [22, 43, 45, 46, 81, 84, 85, 88, 95, 99, 116, 118, 119, 124, 126, 129, 136],
}
GREY = {'pseudo_Power conversion system (NuScale)': [0, 1, 2, 3, 4, 5, 6, 8, 13, 14]}
CONFLICT = {('pseudo_CSS (APR1400)', 64): 'Labeled open and drawn hollow, but the tag next to it reads FL.LC; '
                                          'its twin valve 003 (symbol 65) is solid black.'}
HOLLOW_LC = {SANO: [42, 47, 49]}
TAG = re.compile(r'^(N\.?C\.?|L\.?C\.?|FL[.,]LC|LC[.,]FL|NC[-/]FAI|FL)$')

rows = list(csv.DictReader(open(f'{V3}/symbol_classes/symbol_classes.csv')))
idx = {(r['page'], int(r['box_id'])): r for r in rows}


def tag_near(r):
    """The position tag next to a valve (LC, NC, FL ...), from the verified text of its page."""
    items = json.load(open(f'{V3}/text/{r["page"]}.json'))['items']
    x0, y0, x1, y1 = (float(r[k]) for k in ('x0', 'y0', 'x1', 'y1')); cx, cy, sz = (x0 + x1) / 2, (y0 + y1) / 2, max(x1 - x0, y1 - y0)
    near = sorted((((t['box'][0] + t['box'][2]) / 2 - cx) ** 2 + ((t['box'][1] + t['box'][3]) / 2 - cy) ** 2, t['text'].strip())
                  for t in items if TAG.match(t['text'].strip().upper().replace(' ', '')))
    return near[0][1] if near and near[0][0] ** .5 < 2.5 * sz else ''


out, added = [], []
for page, boxes in SOLID_OPEN.items():
    for b in boxes:
        r = idx[(page, b)]; assert r['normal_position'] == 'open', (page, b)
        t = SOLID_WHY.get(page) or (f'tag {tag_near(r)} next to it' if tag_near(r) else '')
        out.append(('normal_position', page, str(b), r['class'], 'change: closed',
                    'labeled open, but the valve body is solid black: normally closed' + (f' ({t})' if t else '')))
for (page, b), why in CONFLICT.items():
    assert idx[(page, b)]['normal_position'] == 'open', (page, b); added.append(('normal_position', page, str(b), idx[(page, b)]['class'], why))
for lists, why in ((SHADED_OPEN, 'Labeled open, but the valve body is dotted (shaded), not hollow.'),
                   (GREY, 'Labeled open. The body is filled grey, not black: this drawing fills every valve in one of three greys.')):
    for page, boxes in lists.items():
        for b in boxes:
            r = idx[(page, b)]; assert r['normal_position'] == 'open', (page, b)
            added.append(('normal_position', page, str(b), r['class'], why))
for r in rows:
    tags = [t for t in r['review'].split(';') if t]
    if 'fan_or_pump' in tags:
        n = r['note'].lower()
        why = ('blower symbol labeled Gland Steam Exhauster' if 'exhauster' in n else
               'vane axial fan symbol, labeled as a supply or exhaust fan' if 'vane axial' in n else
               'centrifugal fan symbol inside an air handling unit, air cleaning unit or cubicle cooler')
        out.append(('fan_or_pump', r['page'], r['box_id'], r['class'], 'ok: FAN', why))
    if 'normal_position' in tags and r['normal_position'] == 'closed' and 'stippl' not in r['note'].lower():
        if r['class'].startswith('DAMPER_'): why = "solid square: the APR1400 legend's normally closed damper"
        elif int(r['box_id']) in HOLLOW_LC.get(r['page'], []): why = 'drawn hollow but marked L.C. (locked closed): normally closed'
        else: why = 'solid black valve body: normally closed' + ('; marked locked closed' if r['locked'] == 'LC' else '')
        out.append(('normal_position', r['page'], r['box_id'], r['class'], 'ok: closed', why))
keys = [(o[1], o[2]) for o in out if o[0] == 'normal_position'] + [(a[1], a[2]) for a in added]
assert len(keys) == len(set(keys)), 'a box is listed twice'
for name, data, head in (('prechecked', out, ['sheet', 'page', 'box_id', 'class', 'decision', 'why']),
                         ('added', added, ['sheet', 'page', 'box_id', 'class', 'why'])):
    with open(f'{OUT}/code/{name}.csv', 'w', newline='') as f:
        w = csv.writer(f); w.writerow(head); w.writerows(sorted(data))
print(len(out), 'rows decided:', {d: sum(1 for o in out if o[4] == d) for d in ('ok: FAN', 'ok: closed', 'change: closed')},
      '|', len(added), 'valves added to the review')
