import io, random, sys, cv2, numpy as np, requests, torch, torch.nn.functional as F
from pathlib import Path
from PIL import Image, ImageDraw

ROOT = Path(__file__).resolve().parent.parent
OUT = ROOT / "lora_toy_final"
MODEL = "stable-diffusion-v1-5/stable-diffusion-inpainting"
PROMPT = "a photo of sks plush toy"
STEPS, LR, RANK, SIZE = 2000, 1e-4, 8, 512

# --- reference photos: toy box (x, y, side) and head box (fractions of the toy box) ---
# 01.jpg is the test photo with the head visible, so it is never used here
URL = "https://raw.githubusercontent.com/google/dreambooth/main/dataset/monster_toy/"
BOXES = {"00": ((288, 360, 936), (.28, .05, .65, .40)), "02": ((144, 263, 972), (.36, .04, .75, .42)),
         "03": ((407, 385, 756), (.35, .06, .72, .40)), "04": ((126, 137, 1188), (.32, .07, .74, .45))}
FULL = ROOT / "data" / "toy_full"; FULL.mkdir(parents=True, exist_ok=True)
refs = []
for name, ((bx, by, s), hf) in BOXES.items():
    p = FULL / f"{name}.jpg"
    if not p.exists():
        r = requests.get(URL + p.name, timeout=60); r.raise_for_status(); p.write_bytes(r.content)
    head = (bx + hf[0] * s, by + hf[1] * s, bx + hf[2] * s, by + hf[3] * s)
    refs.append((Image.open(io.BytesIO(p.read_bytes())).convert("RGB"), (bx, by, s), head))

# --- target photo: find the black box, never learn from it ---
tgt = np.array(Image.open(sys.argv[1]).convert("RGB").resize((SIZE, SIZE)))
dark = (tgt.max(axis=2) < 12).astype(np.uint8)
_, _, st, _ = cv2.connectedComponentsWithStats(dark)
i = 1 + st[1:, cv2.CC_STAT_AREA].argmax(); hx, hy, hw, hh = st[i, :4]
hole = np.zeros((SIZE, SIZE), np.uint8); hole[max(hy - 4, 0):hy + hh + 5, max(hx - 4, 0):hx + hw + 5] = 255
tgt = cv2.inpaint(tgt, hole, 5, cv2.INPAINT_TELEA)      # rough fill, so the black box isn't learned
hole = torch.from_numpy(hole / 255.0).float()[None, None]

to_t = lambda a: torch.from_numpy(np.array(a)).permute(2, 0, 1)[None].float() / 127.5 - 1

def random_boxes():
    m = torch.zeros(1, 1, SIZE, SIZE)
    for _ in range(random.randint(1, 3)):
        w, h = random.randint(80, 220), random.randint(80, 220)
        x, y = random.randint(0, SIZE - w), random.randint(0, SIZE - h)
        m[..., y:y + h, x:x + w] = 1
    return m

def sample():
    """returns image, mask (1 = fill in), and where the loss counts"""
    if random.random() < 0.3:                            # visible part of the target photo
        return to_t(tgt), torch.maximum(random_boxes(), hole), 1 - hole
    im, (bx, by, s), head = random.choice(refs)          # reference, zoomed to match the target
    side = min(s * random.uniform(1.0, 1.45), *im.size)
    j = 0.06 * side
    x0 = min(max(bx + s / 2 - side / 2 + random.uniform(-j, j), 0), im.width - side)
    y0 = min(max(by + s / 2 - side / 2 + random.uniform(-j, j), 0), im.height - side)
    img = im.resize((SIZE, SIZE), Image.LANCZOS, box=(x0, y0, x0 + side, y0 + side))
    m = random_boxes()
    if random.random() < 0.6:                            # often hide the head, like the real task
        k = SIZE / side; q = lambda: random.uniform(-12, 12)
        a, b = (head[0] - x0) * k + q(), (head[1] - y0) * k + q()
        c, d = (head[2] - x0) * k + q(), (head[3] - y0) * k + q()
        m = torch.zeros(1, 1, SIZE, SIZE); m[..., max(int(b), 0):int(d), max(int(a), 0):int(c)] = 1
    return to_t(img), m, torch.ones(1, 1, SIZE, SIZE)

# --- preview: check this picture before a long run ---
prev = Image.new("RGB", (6 * 256, 2 * 256))
for k in range(12):
    im, m, _ = sample()
    a = ((im * (m < 0.5))[0].permute(1, 2, 0).numpy() + 1) * 127.5
    prev.paste(Image.fromarray(a.astype(np.uint8)).resize((256, 256)), (k % 6 * 256, k // 6 * 256))
(ROOT / "figures").mkdir(exist_ok=True); prev.save(ROOT / "figures" / "train_preview.png")
print("saved figures/train_preview.png")
if "--preview" in sys.argv: sys.exit()

# --- model ---
from diffusers import StableDiffusionInpaintPipeline
from diffusers.utils import convert_state_dict_to_diffusers
from peft import LoraConfig
from peft.utils import get_peft_model_state_dict
dev = "mps"
pipe = StableDiffusionInpaintPipeline.from_pretrained(MODEL, variant="fp16", dtype=torch.float32)
vae, unet, te, tok, sched = pipe.vae, pipe.unet, pipe.text_encoder, pipe.tokenizer, pipe.scheduler
for m in (vae, unet, te): m.requires_grad_(False); m.to(dev)
unet.add_adapter(LoraConfig(r=RANK, lora_alpha=RANK, init_lora_weights="gaussian",
                            target_modules=["to_q", "to_k", "to_v", "to_out.0"]))
unet.enable_gradient_checkpointing(); unet.train()
params = [p for p in unet.parameters() if p.requires_grad]
opt = torch.optim.AdamW(params, lr=LR)

def embed(text):
    ids = tok(text, padding="max_length", max_length=tok.model_max_length, return_tensors="pt").input_ids
    with torch.no_grad(): return te(ids.to(dev))[0]
text, empty = embed(PROMPT), embed("")

def save():
    OUT.mkdir(exist_ok=True)
    StableDiffusionInpaintPipeline.save_lora_weights(
        OUT, unet_lora_layers=convert_state_dict_to_diffusers(get_peft_model_state_dict(unet)))

sf, avg = vae.config.scaling_factor, []
for step in range(1, STEPS + 1):
    img, mask, keep = (v.to(dev) for v in sample())
    with torch.no_grad():
        lat = vae.encode(img).latent_dist.sample() * sf
        mlat = vae.encode(img * (mask < 0.5)).latent_dist.sample() * sf
    m64 = F.interpolate(mask, size=lat.shape[-2:])
    w = 1 - F.max_pool2d(1 - keep, 8)                    # 0 on the real hole, 1 elsewhere
    noise = torch.randn_like(lat)
    t = torch.randint(0, sched.config.num_train_timesteps, (1,), device=dev)
    x = torch.cat([sched.add_noise(lat, noise, t), m64, mlat], dim=1)
    pred = unet(x, t, encoder_hidden_states=empty if random.random() < 0.1 else text).sample
    loss = ((pred - noise) ** 2 * w).sum() / (w.sum() * 4)
    loss.backward(); opt.step(); opt.zero_grad()
    avg.append(loss.item())
    if step % 50 == 0: print(f"step {step}/{STEPS}  avg loss {np.mean(avg[-50:]):.4f}", flush=True)
    if step % 500 == 0: save(); print("saved LoRA to", OUT, flush=True)
print("done")
