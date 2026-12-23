"""Predict again with the saved re-scorer models of a tag (4 fold models for the training pages out of fold, the model on
all 40 training pages for the test pages), e.g. with REL_TTA=4 (left-right and up-down flips). No training.
The models are linked under the new tag, so frs_light.py <new tag> redoes the light-line pages the same way.

  REL_TTA=4 <environment of rel_model2.py> python repredict_tta.py <tag> <new tag> <gpu>
"""
import os, sys
import numpy as np, torch
import rel_model2 as M

tag, new, gpu = sys.argv[1:4]; dev = f"cuda:{gpu}"; F = M.V1.folds5(); R = M.OUTD
fl = os.environ.get("REL_FLAGS", "").split(",")
def load(k):
    m = M.PRT2(use_det=False, nview=int(os.environ.get("REL_NVIEW", 7)), use_line="noline" not in fl, use_text="notext" not in fl).to(dev)
    m.load_state_dict(torch.load(f"{R}/{tag}_fold{k}.pt", map_location=dev)); return m
for k, pages in [(k, F[k]) for k in range(len(F))] + [("full", M.sp["B_test"])]:
    m = load(k); res = {n: M.predict(m, M.V1.load(n), M.page_img(n), dev, 2) for n in pages}
    np.save(f"{R}/{new}_fold{k}.npy", res, allow_pickle=True)
    if not os.path.exists(f"{R}/{new}_fold{k}.pt"): os.symlink(f"{R}/{tag}_fold{k}.pt", f"{R}/{new}_fold{k}.pt")
    print("REPRED", k, len(res), flush=True)
