import sys, torch, numpy as np, cv2
from pathlib import Path
from PIL import Image, ImageDraw
from diffusers import AutoPipelineForInpainting

ROOT = Path(__file__).resolve().parent.parent
OUT = ROOT / "figures"; OUT.mkdir(exist_ok=True)

# usage: python src/inpaint_ref.py occluded.png reference.png
img = Image.open(sys.argv[1]).convert("RGB").resize((512, 512))
ref = Image.open(sys.argv[2]).convert("RGB").resize((512, 512))

# find the black box = the gap
dark = (np.array(img).max(axis=2) < 12).astype(np.uint8)
n, _, stats, _ = cv2.connectedComponentsWithStats(dark)
i = 1 + stats[1:, cv2.CC_STAT_AREA].argmax()
x, y, w, h = stats[i, :4]
mask = Image.new("L", img.size, 0)
ImageDraw.Draw(mask).rectangle([x - 4, y - 4, x + w + 4, y + h + 4], fill=255)

pipe = AutoPipelineForInpainting.from_pretrained(
    "stable-diffusion-v1-5/stable-diffusion-inpainting", variant="fp16",
    dtype=torch.float32, safety_checker=None).to("mps")
pipe.load_lora_weights(str(ROOT / "lora_toy"))
pipe.load_ip_adapter("h94/IP-Adapter", subfolder="models", weight_name="ip-adapter_sd15.bin")
pipe.set_ip_adapter_scale(1.0)          # how strongly to copy the reference (0 to 1)

result = pipe(prompt="a photo of sks plush toy", image=img, mask_image=mask,
              ip_adapter_image=ref, num_inference_steps=40,
              generator=torch.manual_seed(0)).images[0]

# reference | with gap | filled in
grid = Image.new("RGB", (512 * 3, 512), "white")
for k, im in enumerate([ref, img, result]): grid.paste(im, (k * 512, 0))
grid.save(OUT / "inpaint_ref_result.png")
print("saved", OUT / "inpaint_ref_result.png")
result.save(OUT / "filled_lora.png")