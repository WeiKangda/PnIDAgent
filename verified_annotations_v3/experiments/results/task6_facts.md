# Task 6: two facts for the paper (draft)

Items marked **[TO CONFIRM]** still need the author's confirmation.

## 1. Teacher detectors and initial checkpoint of the base detector

The base detector (soup5) is a weight average of five YOLO11x models trained in sequence, all descending from the
COCO-pretrained Ultralytics `yolo11x.pt`. That checkpoint was first trained on a cleaned P&ID detection set built mainly
from the synthetic Digitize-PID drawings (2,850 training images, `yolo_cleaned_v1`), then adapted to real nuclear P&IDs
with pseudo labels. The pseudo labels of the 65 real pages are the union of two teacher detectors: a YOLO11x detector
trained on pseudo-labeled real pages (`pseudo_v2_clean`, confidence >= 0.5 at 1280 px) and a detector trained on
synthetic pages built from the AP1000 / APR1400 legend symbols (`synth_det_v2`, confidence >= 0.4). Neither teacher saw a
human-drawn box of the 65 pages; the later stages add synthetic pages made from legend symbols and real page crops.

Suggested sentence: *"The base detector is a weight average of five YOLO11x models initialized from the COCO-pretrained
checkpoint and trained on synthetic P&IDs (Digitize-PID and legend-based renderings) and on the 65 real pages with pseudo
labels from two teacher detectors (a YOLO11x detector on pseudo-labeled real pages and a detector trained on legend-based
synthetic pages); no human box of the 65 pages was used."* (The description of `yolo_cleaned_v1` was confirmed by the author.)

## 2. Who did which part of the annotation work

All three parts below were done with Claude Code (Anthropic; model Claude Opus), run on the author's server and directed
by the author, Xinqi Su (Ph.D. student in computer science). The AI read the drawings as images (full pages, zoomed crops and
overlays drawn by scripts), wrote and ran the scripts, and reported every change; the author decided the labeling rules,
reviewed the results and approved every published change.

- **Independent connectivity audit (November 2026).** The connectivity of the 50 pages added in the second round was
  built by four Claude Code agents. Four other agents, which had not built them, then audited every page: each link,
  open pipe end and crossing was checked against the drawing on zoomed renderings. Each finding was checked again on the
  drawing by the coordinating session before it was fixed through the recorded manual edits, and every page was rebuilt
  and re-checked with the seven automatic checks. Judgment calls were listed for the author **[TO CONFIRM: whether the
  author reviewed the judgment calls]**.
- **Second review of the symbol classes (November 2026).** Four Claude Code agents reviewed all 3,488 labels (about 870
  each) using evidence images (the symbol crop, the matched legend entry and the drawing text), full-resolution crops,
  the drawings' own legends and the legend PDFs. Every proposed change was checked again on the crop before it was
  applied: 67 labels were corrected and 56 uncertain rows resolved.
- **Legend library.** The 962 legend entries were extracted from the AP1000 and APR1400 legend PDFs **[TO CONFIRM: by
  whom and with which tool, July 2026]**. The derived files (location of every legend symbol on the 600 dpi pages by
  template matching, PP-OCRv5 reading of the printed descriptions, the link of every symbol box to its legend entry
  with DINOv2 features among hand-fixed candidates) were made with Claude Code.
