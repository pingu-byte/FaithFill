import sys, torch, numpy as np, cv2, lpips
from pathlib import Path
from PIL import Image, ImageDraw
from diffusers import AutoPipelineForInpainting
from skimage.metrics import peak_signal_noise_ratio as psnr, structural_similarity as ssim
from transformers import AutoImageProcessor, AutoModel

ROOT = Path(__file__).resolve().parent.parent
OUT = ROOT / "figures" / "bench"; OUT.mkdir(parents=True, exist_ok=True)
SEEDS = [0, 1, 2, 3, 4]

# usage: python src/benchmark.py occluded.jpg reference.png original.jpg
load = lambda p: Image.open(p).convert("RGB").resize((512, 512))
img, ref, orig = map(load, sys.argv[1:4])

dark = (np.array(img).max(axis=2) < 12).astype(np.uint8)
n, _, st, _ = cv2.connectedComponentsWithStats(dark)
i = 1 + st[1:, cv2.CC_STAT_AREA].argmax(); x, y, w, h = st[i, :4]
mask = Image.new("L", img.size, 0)
ImageDraw.Draw(mask).rectangle([x - 4, y - 4, x + w + 4, y + h + 4], fill=255)
crop = lambda a: np.array(a)[y:y + h, x:x + w]
O = crop(orig)

# --- metrics ---
_load = torch.load
torch.load = lambda *a, **k: _load(*a, **{**k, "weights_only": False})
lp_model = lpips.LPIPS(net="alex", verbose=False); torch.load = _load
proc = AutoImageProcessor.from_pretrained("facebook/dinov2-small")
dino = AutoModel.from_pretrained("facebook/dinov2-small")
t = lambda a: torch.tensor(a).permute(2, 0, 1)[None].float() / 127.5 - 1
def feat(a):
    with torch.no_grad(): return dino(**proc(Image.fromarray(a), return_tensors="pt")).pooler_output
fO = feat(O)
def score(res):
    r = crop(res)
    return [psnr(O, r), ssim(O, r, channel_axis=2), lp_model(t(O), t(r)).item(),
            torch.nn.functional.cosine_similarity(fO, feat(r)).item()]

# --- model ---
pipe = AutoPipelineForInpainting.from_pretrained(
    "stable-diffusion-v1-5/stable-diffusion-inpainting", variant="fp16",
    dtype=torch.float32, safety_checker=None).to("mps")
pipe.set_progress_bar_config(disable=True)
pipe.load_ip_adapter("h94/IP-Adapter", subfolder="models", weight_name="ip-adapter_sd15.bin")

def run(name, prompt, ip_scale):
    pipe.set_ip_adapter_scale(ip_scale)
    rows = []
    for s in SEEDS:
        res = pipe(prompt=prompt, image=img, mask_image=mask, ip_adapter_image=ref,
                   num_inference_steps=40, generator=torch.manual_seed(s)).images[0]
        res.save(OUT / f"{name}_seed{s}.png"); rows.append(score(res))
        print(f"  {name} seed {s} done")
    return name, np.array(rows)

results = [run("no_ref", "a red plush toy", 0.0),
           run("ip_adapter", "a red plush toy", 0.8)]
pipe.load_lora_weights(str(ROOT / "lora_toy_final"))
results += [run("lora_only", "a photo of sks plush toy", 0.0),
            run("ip+lora", "a photo of sks plush toy", 0.8)]

print(f"\n{'method':<12}{'PSNR ↑':>16}{'SSIM ↑':>16}{'LPIPS ↓':>16}{'DINO ↑':>16}")
for name, r in results:
    m, s = r.mean(0), r.std(0)
    print(f"{name:<12}" + "".join(f"{a:>10.3f} ±{b:.3f}" for a, b in zip(m, s)))