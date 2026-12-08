"""Apply the decisions of the class review (../review_decisions.csv: page, box_id, field, current, corrected, sheet,
reason) to ../symbol_classes.csv and the files that follow from it: ../symbol_classes.json, ../classes.csv (counts),
../ft_component_types.csv, ../labels/<page>.txt (class index) and ../../stats.json (normally closed, PRA-modeled).
The fault-tree type and the PRA flag of a changed box are derived again from its class and actuator, as in
derive_classes.py. Each decision names the value it replaces; a box that already has the corrected value is skipped,
so the script can be run again.

  python apply_review.py        (then render_overlays.py, make_class_reference.py, update_legend_classes.py)
"""
import collections, csv, io, json, os
import derive_classes as D

HERE = os.path.dirname(os.path.abspath(__file__)); OUT = os.path.dirname(HERE); V = os.path.dirname(OUT)
FIELDS = ("class", "actuator", "normal_position", "locked")


def ft_of():
    ft2 = {r["class|actuator"]: r["ft_component_type"] for r in csv.DictReader(open(f"{D.SC}/ft_component_types.csv", encoding="utf-8"))}

    def ft(cls, act):
        for k in (f"{cls}|{act}", f"{cls}|*"):
            if k in D.FT_V3: return D.FT_V3[k]
        prev = next(c[3] for c in D.CLASSES if c[0] == cls)
        if cls in ("FILTER", "STRAINER") or prev != cls: return ""
        return ft2.get(f"{prev}|{act}", ft2.get(f"{prev}|*", ""))
    return ft


def write_csv(path, rows, header=None):
    b = io.StringIO()
    if header: w = csv.DictWriter(b, fieldnames=header, lineterminator="\n"); w.writeheader(); w.writerows(rows)
    else: csv.writer(b, lineterminator="\n").writerows(rows)
    open(path, "w", newline="", encoding="utf-8").write(b.getvalue())


def main():
    rows = list(csv.DictReader(open(f"{OUT}/symbol_classes.csv", encoding="utf-8"))); header = list(rows[0])
    at = {(r["page"], r["box_id"]): r for r in rows}; ft = ft_of()
    names = [l.strip() for l in open(f"{OUT}/classes.txt") if l.strip()]
    applied, skipped, pages = 0, 0, set()
    for d in csv.DictReader(open(f"{OUT}/review_decisions.csv", encoding="utf-8")):
        r = at[(d["page"], str(d["box_id"]))]; f = d["field"]; assert f in FIELDS, f
        if r[f] == d["corrected"]: skipped += 1; continue
        assert r[f] == d["current"], (d["page"], d["box_id"], f, r[f], d["current"])
        r[f] = d["corrected"]; applied += 1; pages.add(d["page"])
        if f in ("class", "actuator"):
            assert r["class"] in names, r["class"]
            r["ft_component_type"] = ft(r["class"], r["actuator"]); r["pra_modeled"] = "no" if r["class"] in D.NOT_PRA else "yes"
    write_csv(f"{OUT}/symbol_classes.csv", rows, header)
    by_page = collections.defaultdict(list)
    for o in rows: by_page[o["page"]].append({k: v for k, v in o.items() if k != "page"})
    open(f"{OUT}/symbol_classes.json", "w", encoding="utf-8").write(json.dumps(by_page, indent=0, ensure_ascii=False))
    count = collections.Counter(o["class"] for o in rows)
    cl = list(csv.reader(open(f"{OUT}/classes.csv", encoding="utf-8")))
    write_csv(f"{OUT}/classes.csv", [cl[0]] + [c[:-1] + [str(count.get(c[0], 0))] for c in cl[1:]])
    write_csv(f"{OUT}/ft_component_types.csv", [["class|actuator", "ft_component_type"]] +
              [[k, v] for k, v in sorted({f"{o['class']}|{o['actuator']}": o["ft_component_type"] for o in rows}.items())])
    for p in sorted(pages):
        lab = [l for l in open(f"{OUT}/labels/{p}.txt") if l.strip()]; L = by_page[p]
        assert len(lab) == len(L) and sorted(int(o["box_id"]) for o in L) == list(range(len(L))), p
        for o in L: lab[int(o["box_id"])] = f"{names.index(o['class'])} " + " ".join(lab[int(o['box_id'])].split()[1:]) + "\n"
        open(f"{OUT}/labels/{p}.txt", "w").write("".join(lab))
    st = json.load(open(f"{V}/stats.json"))
    for p in pages:
        st[p]["normally_closed"] = sum(o["normal_position"] == "closed" for o in by_page[p])
        st[p]["pra_modeled_symbols"] = sum(o["pra_modeled"] == "yes" for o in by_page[p])
    open(f"{V}/stats.json", "w").write(json.dumps(st, indent=1))
    print(f"{applied} decisions applied, {skipped} already in place; {len(pages)} pages changed")


if __name__ == "__main__":
    main()
