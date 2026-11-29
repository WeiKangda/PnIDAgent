"""Paths of the pipeline, read from config.json next to this file (or the file named by the environment variable
PNID_CONFIG). Relative paths in the config are relative to the config file. Every script imports this module; no
script contains an absolute path."""
import json, os

_F = os.environ.get("PNID_CONFIG", os.path.join(os.path.dirname(os.path.abspath(__file__)), "config.json"))
_C = json.load(open(_F)); _B = os.path.dirname(os.path.abspath(_F))


def _p(key, default=None):
    v = _C.get(key, default)
    return v if v is None or os.path.isabs(v) else os.path.normpath(os.path.join(_B, v))


RELEASE = _p("release", "../..")                         # the verified_annotations_v3 folder
WORK = _p("work", "../../../work_v3")                      # every output: caches, datasets, runs, model weights, predictions
SOUP5 = _p("soup5_weights")                               # base detector (YOLO11x weight average)
CNN_PRE = _p("crop_encoder_weights")                      # crop encoder pretrained without labels (pretrain_cnn.py)
PRETRAIN_DATASETS = _p("pretrain_datasets")               # only for pretrain_cnn.py: the pseudo-labeled YOLO datasets
OCR_RAW = _p("ocr_raw", os.path.join(RELEASE, "experiments", "results", "text_ocr", "raw"))
LAB = os.path.join(RELEASE, "labels")                     # symbol boxes, YOLO format
IMG = os.path.join(RELEASE, "topology_verified", "images")
LINES = os.path.join(RELEASE, "experiments", "gt_lines")  # the pipe-line layer of the connectivity
SPLIT = os.path.join(RELEASE, "experiments", "split.json")
FOLDS_PIPE = os.path.join(RELEASE, "experiments", "folds", "pipe_unet_2folds.json")
FOLDS_DET = os.path.join(RELEASE, "experiments", "folds", "detectors_4folds.json")
FOLDS_RESCORER = os.path.join(RELEASE, "experiments", "folds", "rescorer_5folds.json")
os.makedirs(WORK, exist_ok=True)


def lines(page):
    """Pipe segments of a page in the line layer of the connectivity (solid and dashed flow pipes)."""
    d = json.load(open(os.path.join(LINES, f"{page}.json")))
    return d["solid"] + d.get("dashed", [])


def crop_encoder(name=None):
    """Weights of the crop encoder: the configured pretrained encoder, or WORK/<name>.pt."""
    return CNN_PRE if not name or name == "cnn_weakpre" else os.path.join(WORK, f"{name}.pt")
