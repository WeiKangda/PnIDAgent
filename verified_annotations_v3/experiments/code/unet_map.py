"""One U-Net map of one page image, in its own process (the U-Nets of the official version differ in encoder, input
channels and outputs, which pipe_seg.py reads from the environment at import). Writes the pipe probability times the ink
mask (gray < 160) as an 8-bit PNG, as `pipe_seg.py predict` does; with PIPE_JCT=1 also <out>_jct.png (B line ends,
G branches, R symbol contacts). Used by `pipeline.py --image ... --v3`.

  [PIPE_COORD=1 PIPE_ENC=cnxs [PIPE_JCT=1]] python unet_map.py <gray page png> <weights, relative to WORK> <out png> <gpu>
"""
import sys
import cv2, numpy as np, torch
import cfg, pipe_seg as ps

src, weights, out, gpu = sys.argv[1:5]; dev = f"cuda:{gpu}" if gpu.isdigit() else gpu
g = cv2.imread(src, 0); m = ps.UNet().to(dev).eval(); m.load_state_dict(torch.load(f"{cfg.WORK}/{weights}", map_location=dev))
r = ps.infer(m, g, dev, heads=True); p = (r[0] if ps.JCT else r) * (g < 160)
cv2.imwrite(out, (p * 255).astype(np.uint8))
if ps.JCT: cv2.imwrite(out[:-4] + "_jct.png", (r[1].transpose(1, 2, 0) * 255).astype(np.uint8))
