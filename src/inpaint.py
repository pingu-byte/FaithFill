import sys, torch, numpy as np, cv2
from pathlib import Path
from PIL import Image, ImageDraw
from diffusers import AutoPipelineForInpainting

ROOT = Path(__file__).resolve().parent.parent
OUT = ROOT / "figures"; OUT.mkdir(exist_ok=True)

# usage: python src/inpaint.py image.png "prompt"
img_path = sys.argv[1]
prompt = sys.argv[2] if len(sys.argv) > 2 else "a photo, natural, high quality"

img = Image.open(img_path).convert("RGB")
scale = 512 / max(img.size)
img = img.resize((round(img.width * scale / 8) * 8, round(img.height * scale / 8) * 8))

# find the largest pure-black area = the gap to fill
dark = (np.array(img).max(axis=2) < 12).astype(np.uint8)
n, _, stats, _ = cv2.connectedComponentsWithStats(dark)
i = 1 + stats[1:, cv2.CC_STAT_AREA].argmax()
x, y, w, h = stats[i, :4]
box = [x - 4, y - 4, x + w + 4, y + h + 4]          # small margin around the edges

mask = Image.new("L", img.size, 0)
ImageDraw.Draw(mask).rectangle(box, fill=255)        # white = fill this in

pipe = AutoPipelineForInpainting.from_pretrained(
    "stabilityai/stable-diffusion-2-inpainting", torch_dtype=torch.float32).to("mps")
result = pipe(prompt=prompt, image=img, mask_image=mask,
              width=img.width, height=img.height, num_inference_steps=30).images[0]

# side by side: with gap | filled in
W, H = img.size
grid = Image.new("RGB", (W * 2, H), "white")
grid.paste(img, (0, 0)); grid.paste(result, (W, 0))
grid.save(OUT / "inpaint_result.png")
print("saved", OUT / "inpaint_result.png")