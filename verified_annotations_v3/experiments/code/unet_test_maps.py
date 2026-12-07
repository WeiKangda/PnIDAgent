"""Pipe probability of the test pages from one U-Net (e.g. the first-version U-Net trained on all 40 training pages):
  PIPE_TAG=<tag> python unet_test_maps.py <gpu> <model name>  -> WORK/pipe_seg<tag>/<test page>.png (prob x255 on ink)"""
import sys, cv2, numpy as np, torch
import pipe_seg as ps
dev = f"cuda:{sys.argv[1]}"; m = ps.UNet().to(dev).eval(); m.load_state_dict(torch.load(f"{ps.OUT}/unet_{sys.argv[2]}.pt", map_location=dev))
for n in ps.sp["B_test"]:
    g, ink = ps.page(n); cv2.imwrite(f"{ps.OUT}/{n}.png", (ps.infer(m, g, dev) * ink * 255).astype(np.uint8))
print("TEST_MAPS_DONE", ps.OUT)
