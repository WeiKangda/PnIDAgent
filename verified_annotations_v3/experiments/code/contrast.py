"""Pages whose pipes are drawn as light, thin (anti-aliased) lines on white paper: their pipe ink is lighter than the
gray level 160 that the pipeline takes as ink, so the U-Net and the line extraction do not see the pipes.

Detection, from the image alone (no label): white paper (median gray >= 250) and long horizontal / vertical lines that
are mostly light: the total length of runs of at least 60 px (3300 px scale) under gray 235 is at least RATIO times the
length under gray 160. RATIO = 2.2 was set on the training pages: it selects the one training page whose pipes are
light (HVAC_APR1400_p3, ratio 2.49) and no other (the highest is 1.98). Scanned pages have gray paper and are never
selected.

Correction: the light strokes are darkened linearly towards black, gray' = 255 - k (255 - gray), with k chosen so
that the median gray of the light line pixels becomes TARGET (80, the gray of ordinary pipe ink); white stays white
and black stays black.

This correction was added after the test pages had been scored (three APR1400 test pages got almost no pipe
segments); the results with it are reported apart from the second version (results/pipeline_v2_light/).
"""
import cv2
import numpy as np

RATIO, TARGET, PAPER = 2.2, 80.0, 250


def _long_runs(m, L):
    return cv2.morphologyEx(m, cv2.MORPH_OPEN, np.ones((1, L), np.uint8)) | cv2.morphologyEx(m, cv2.MORPH_OPEN, np.ones((L, 1), np.uint8))


def light_line_ratio(g):
    """(median gray, ratio of the long-run length under 235 to the one under 160, the long light-run mask)."""
    L = max(12, int(60 * max(g.shape) / 3300))
    light = _long_runs((g < 235).astype(np.uint8), L); dark = _long_runs((g < 160).astype(np.uint8), L)
    return float(np.median(g)), float(light.sum()) / max(1, int(dark.sum())), light


def normalize(g):
    """(gray image to use, k) for a light-line page; (g, None) for every other page."""
    med, r, light = light_line_ratio(g)
    if med < PAPER or r < RATIO: return g, None
    q = float(np.median(g[light > 0]))
    k = (255.0 - TARGET) / max(1.0, 255.0 - q)
    return np.clip(255.0 - k * (255.0 - g.astype(np.float32)), 0, 255).astype(np.uint8), round(k, 2)
