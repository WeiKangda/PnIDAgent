"""Task 2 result files from the predictions of finetune.py:
  results/symbol_detection/test_predictions_finetuned.json   the model fine-tuned on the 40 training pages, on the 25 test pages
  results/symbol_detection/oof_predictions_finetuned.json    the 40 training pages, each from the fold model fine-tuned without its fold
  python export_finetune.py"""
import json, os
import cfg
RES = os.path.join(cfg.RELEASE, "experiments", "results", "symbol_detection"); F = f"{cfg.WORK}/finetune"
F4 = json.load(open(cfg.FOLDS_DET)); short = lambda n: n[7:] if n.startswith("pseudo_") else n
meta = {"format": "[x0, y0, x1, y1, score] in pixels of topology_verified/images/<page>.png",
        "method": "base detector (soup5) fine-tuned on verified training pages: 1280 px tiles of the pages scaled by 1280/3300 (x3) + 800 replay tiles of its own training data, 20 epochs, SGD lr 0.001",
        "selection": "page size adaptive between 1280 and 2048, conf 0.10, NMS IoU 0.5, score >= 0.50 (as the base detector)"}
test = json.load(open(f"{F}/A_B.json"))
json.dump({**meta, "models": "fine-tuned on all 40 training pages", "pages": {short(n): v for n, v in sorted(test.items())}}, open(f"{RES}/test_predictions_finetuned.json", "w"))
oof = {}
for k in F4:
    d = json.load(open(f"{F}/{k}_{k}.json")); assert set(d) == set(F4[k]); oof.update(d)
assert len(oof) == 40
json.dump({**meta, "models": "each training page from the model fine-tuned on the other 3 folds (detectors_4folds.json)", "pages": {short(n): v for n, v in sorted(oof.items())}},
          open(f"{RES}/oof_predictions_finetuned.json", "w"))
print("written", len(test), "test pages,", len(oof), "training pages")
