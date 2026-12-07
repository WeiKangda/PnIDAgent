"""The light-line correction (contrast.py) for the re-scorer's inputs: on the pages contrast.normalize selects (light,
thin drawings), the candidate crops and the pipe segments are taken from the darkened page, and the re-scorer predicts
again. The rule is the one of the lines (set on the training page HVAC_APR1400_p3, unchanged); it selects that training
page and four test pages. A training page uses the fold re-scorer and the fold U-Net that did not see it; a test page
the re-scorer and the first U-Net trained on all 40 training pages. The other pages keep their predictions.
Added on 7 December 2026, after the test pages were scored; reported apart.

  python rescore_light.py <oof tag> <full tag> <gpu>
  -> WORK/rel_runs/<oof tag>_light_fold<k>.npy and <full tag>_light_foldfull.npy (then export_selection_ext.py)
Environment of rel_model2.py (REL_STAGEEMB=1 REL_CVCROP=1 REL_CASC=avg_first).
"""
import json, sys
import numpy as np, torch
import cfg, contrast, pipe_seg as ps, rel_model2 as M
from structure import segments
from crop_cnn import crop

oof_tag, full_tag, gpu = sys.argv[1:4]; dev = f"cuda:{gpu}"; R = M.OUTD
sp = json.load(open(cfg.SPLIT)); F5 = M.V1.folds5(); FP = json.load(open(cfg.FOLDS_PIPE))


def unet(path):
    m = ps.UNet().to(dev); m.load_state_dict(torch.load(f"{cfg.WORK}/{path}", map_location=dev)); m.eval(); return m


def redo(n, data, model, un):
    """(probabilities, refined boxes) of page n with the corrected crops and pipes, or None if the rule does not select it."""
    g = M.page_img(n); g2, k = contrast.normalize(g)
    if k is None: return None
    z = dict(np.load(f"{cfg.WORK}/{data}/{n}.npz")); H, W = g.shape
    prob = (np.clip(ps.infer(un, g2, dev), 0, 1) * 255 * (g2 < 160)).astype(np.uint8)
    Hs, Vs, _ = segments(g2, 3300 / max(H, W), ink=prob >= 128)
    L = np.concatenate([np.column_stack([Hs[:, 0], Hs[:, 2] - Hs[:, 3] / 2, Hs[:, 1], Hs[:, 2] + Hs[:, 3] / 2, np.zeros(len(Hs))]),
                        np.column_stack([Vs[:, 2] - Vs[:, 3] / 2, Vs[:, 0], Vs[:, 2] + Vs[:, 3] / 2, Vs[:, 1], np.ones(len(Vs))])]) if len(Hs) + len(Vs) else np.zeros((0, 5))
    z["L"] = L; z["ly"] = np.full(len(L), -1, np.float32)
    if len(z["B"]): z["crops"] = np.array([(crop(g2, b)[0] * 255).astype(np.uint8) for b in z["B"]])
    print(n[7:50], "k", round(k, 2), "pipe segments", len(L), flush=True)
    return M.predict(model, z, g2, dev, 2)


def load_model(path):
    m = M.PRT2(use_det=False, nview=7).to(dev); m.load_state_dict(torch.load(path, map_location=dev)); return m


if __name__ == "__main__":
    for k, pages in enumerate(F5):
        D = np.load(f"{R}/{oof_tag}_fold{k}.npy", allow_pickle=True).item(); model = None
        for n in pages:
            if contrast.normalize(M.page_img(n))[1] is None: continue
            model = model or load_model(f"{R}/{oof_tag}_fold{k}.pt")
            other = next(f for f in FP if n not in FP[f])                    # the fold U-Net that did not see this page
            D[n] = redo(n, "rel_data_pipe", model, unet(f"pipe_seg/unet_{other}.pt"))
        np.save(f"{R}/{oof_tag}_light_fold{k}.npy", D, allow_pickle=True)
    D = np.load(f"{R}/{full_tag}_foldfull.npy", allow_pickle=True).item(); model = load_model(f"{R}/{full_tag}_foldfull.pt"); un = unet("pipe_seg_v1A40/unet_A.pt")
    for n in sp["B_test"]:
        r = redo(n, "rel_data_pipe40", model, un)
        if r is not None: D[n] = r
    np.save(f"{R}/{full_tag}_light_foldfull.npy", D, allow_pickle=True); print("RESCORE_LIGHT_DONE")
