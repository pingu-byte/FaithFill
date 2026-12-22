import sys, torch, numpy as np, cv2
from pathlib import Path
from PIL import Image, ImageDraw
from diffusers import AutoPipelineForInpainting

ROOT = Path(__file__).resolve().parent.parent
load = lambda p: Image.open(p).convert("RGB").resize((512, 512))
img, ref = map(load, sys.argv[1:3])
dark = (np.array(img).max(axis=2) < 12).astype(np.uint8)
n, _, st, _ = cv2.connectedComponentsWithStats(dark)
i = 1 + st[1:, cv2.CC_STAT_AREA].argmax(); x, y, w, h = st[i, :4]
mask = Image.new("L", img.size, 0)
ImageDraw.Draw(mask).rectangle([x - 4, y - 4, x + w + 4, y + h + 4], fill=255)

pipe = AutoPipelineForInpainting.from_pretrained(
    "stable-diffusion-v1-5/stable-diffusion-inpainting", variant="fp16",
    dtype=torch.float32, safety_checker=None).to("mps")
pipe.load_ip_adapter("h94/IP-Adapter", subfolder="models", weight_name="ip-adapter_sd15.bin")
pipe.set_ip_adapter_scale(0.8)
pipe.load_lora_weights(str(ROOT / "lora_toy_multi"), adapter_name="toy")

STRENGTH, COLS = [0.3, 0.6, 1.0], [(3.0, 10), (3.0, 11), (7.5, 10), (7.5, 11)]   # (guidance, seed)
grid = Image.new("RGB", (4 * 300, 3 * 300))
for r, s in enumerate(STRENGTH):
    pipe.set_adapters("toy", adapter_weights=s)
    for c, (g, seed) in enumerate(COLS):
        out = pipe(prompt="a photo of sks plush toy", image=img, mask_image=mask, ip_adapter_image=ref,
                   guidance_scale=g, num_inference_steps=40, generator=torch.manual_seed(seed)).images[0].resize((300, 300))
        ImageDraw.Draw(out).text((8, 280), f"LoRA {s}  guidance {g}  seed {seed}", fill="white")
        grid.paste(out, (c * 300, r * 300))
grid.save(ROOT / "figures" / "sweep.png"); print("saved figures/sweep.png")