import sys, torch, numpy as np, lpips
from PIL import Image
from skimage.metrics import peak_signal_noise_ratio as psnr, structural_similarity as ssim
from transformers import AutoImageProcessor, AutoModel

# usage: python src/evaluate.py original.jpg occluded.jpg result.png
load = lambda p: Image.open(p).convert("RGB").resize((512, 512))
orig, occ, res = map(load, sys.argv[1:4])
O, R = np.array(orig), np.array(res)

# crop to the black box, so we only score the filled-in part
dark = np.array(occ).max(axis=2) < 12
ys, xs = dark.nonzero()
y0, y1, x0, x1 = ys.min(), ys.max() + 1, xs.min(), xs.max() + 1
o, r = O[y0:y1, x0:x1], R[y0:y1, x0:x1]

t = lambda a: torch.tensor(a).permute(2, 0, 1)[None].float() / 127.5 - 1
# lp = lpips.LPIPS(net="alex")(t(o), t(r)).item()
_load = torch.load
torch.load = lambda *a, **k: _load(*a, **{**k, "weights_only": False})   # lpips ships old-format weights
lpips_model = lpips.LPIPS(net="alex")
torch.load = _load                                                       # restore the safe default
lp = lpips_model(t(o), t(r)).item()

proc = AutoImageProcessor.from_pretrained("facebook/dinov2-small")
dino = AutoModel.from_pretrained("facebook/dinov2-small")
with torch.no_grad():
    f = [dino(**proc(Image.fromarray(a), return_tensors="pt")).pooler_output for a in (o, r)]
ds = torch.nn.functional.cosine_similarity(*f).item()

print(f"PSNR  {psnr(o, r):.2f} dB  (higher is better)")
print(f"SSIM  {ssim(o, r, channel_axis=2):.3f}    (higher is better)")
print(f"LPIPS {lp:.3f}    (lower is better)")
print(f"DINO  {ds:.3f}    (higher is better)")