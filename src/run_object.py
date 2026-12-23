"""Train the target-aware LoRA on one DreamBooth object, then benchmark it (4 methods x 5 seeds).

usage: python src/run_object.py grey_sloth_plushie [--preview]
Same settings as train_final_lora.py. The full target photo is only used for scoring.
"""
import gc, random, sys, cv2, numpy as np, requests, torch, torch.nn.functional as F
from pathlib import Path
from PIL import Image, ImageDraw

# target = test photo, ref = photo shown to IP-Adapter
# photos: {id: (object box, head box)} as x0, y0, x1, y1 in fractions of the photo
def px(*v): return tuple(a / 256 for a in v)
OBJECTS = {
    "grey_sloth_plushie": dict(noun="plush toy", desc="a grey sloth plush toy", target="04", ref="01", photos={
        "00": (px(42, 48, 158, 206), px(73, 47, 132, 107)), "01": (px(40, 68, 220, 240), px(84, 67, 166, 141)),
        "02": (px(43, 33, 230, 220), px(99, 32, 189, 123)), "03": (px(70, 44, 203, 202), px(101, 43, 177, 110)),
        "04": (px(56, 38, 189, 200), px(90, 37, 163, 106))}),
    "bear_plushie": dict(noun="plush toy", desc="a brown bear plush toy", target="01", ref="04", photos={
        "00": (px(100, 37, 190, 146), px(103, 37, 170, 97)), "01": (px(70, 32, 198, 205), px(90, 32, 194, 118)),
        "02": (px(60, 29, 195, 200), px(66, 29, 166, 122)), "03": (px(47, 7, 188, 232), px(61, 7, 179, 126)),
        "04": (px(46, 32, 203, 226), px(65, 32, 167, 126))}),
    "robot_toy": dict(noun="robot toy", desc="a white robot toy", target="03", ref="01", photos={
        "00": (px(52, 21, 196, 239), px(88, 21, 167, 99)), "01": (px(60, 18, 198, 227), px(85, 17, 164, 97)),
        "02": (px(64, 40, 181, 217), px(96, 41, 154, 94)), "03": (px(60, 29, 202, 198), px(99, 29, 177, 102)),
        "04": (px(77, 60, 173, 208), px(101, 60, 152, 110))}),
}
STEPS, LR, RANK, SIZE, SEEDS = 2000, 1e-4, 8, 512, [0, 1, 2, 3, 4]
MODEL = "stable-diffusion-v1-5/stable-diffusion-inpainting"
dev = "mps"

if len(sys.argv) < 2 or sys.argv[1] not in OBJECTS:
    sys.exit(f"usage: python src/run_object.py <object> [--preview]\nobjects: {', '.join(OBJECTS)}")
name = sys.argv[1]; cfg = OBJECTS[name]
ROOT = Path(__file__).resolve().parent.parent
DATA, FIG, LORA = ROOT / "data" / "dreambooth" / name, ROOT / "figures" / name, ROOT / "lora_toys" / name
for d in (DATA, FIG, LORA): d.mkdir(parents=True, exist_ok=True)
PROMPT = f"a photo of sks {cfg['noun']}"
random.seed(0); torch.manual_seed(0)

# --- photos ---
photos = {}
for k in cfg["photos"]:
    p = DATA / f"{k}.jpg"
    if not p.exists():
        r = requests.get(f"https://raw.githubusercontent.com/google/dreambooth/main/dataset/{name}/{k}.jpg", timeout=60)
        r.raise_for_status(); p.write_bytes(r.content)
    photos[k] = Image.open(p).convert("RGB")

orig = photos[cfg["target"]].resize((SIZE, SIZE), Image.LANCZOS)            # ground truth: scoring only
ref = photos[cfg["ref"]].resize((SIZE, SIZE), Image.LANCZOS)
x0, y0, x1, y1 = (round(v * SIZE) for v in cfg["photos"][cfg["target"]][1])
img = orig.copy(); ImageDraw.Draw(img).rectangle([x0, y0, x1 - 1, y1 - 1], fill=0)      # head blacked out
mask = Image.new("L", img.size, 0)
ImageDraw.Draw(mask).rectangle([x0 - 4, y0 - 4, x1 + 4, y1 + 4], fill=255)

# --- training samples ---
hole_np = np.array(mask)
tgt = cv2.inpaint(np.array(img), hole_np, 5, cv2.INPAINT_TELEA)              # rough fill made from the blacked-out photo
hole = torch.from_numpy(hole_np / 255.0).float()[None, None]
to_t = lambda a: torch.from_numpy(np.array(a)).permute(2, 0, 1)[None].float() / 127.5 - 1
side_of = lambda b: max(b[2] - b[0], b[3] - b[1])
zoom = 1 / side_of(cfg["photos"][cfg["target"]][0])                          # how much room is around the target object
refs = [k for k in photos if k != cfg["target"]]

def random_boxes():
    m = torch.zeros(1, 1, SIZE, SIZE)
    for _ in range(random.randint(1, 3)):
        w, h = random.randint(80, 220), random.randint(80, 220)
        x, y = random.randint(0, SIZE - w), random.randint(0, SIZE - h)
        m[..., y:y + h, x:x + w] = 1
    return m

def sample():
    """returns image, mask (1 = fill in), and where the loss counts"""
    if random.random() < 0.3:                                                # visible part of the target
        return to_t(tgt), torch.maximum(random_boxes(), hole), 1 - hole
    k = random.choice(refs); im = photos[k]; W = im.width
    b, head = ([v * W for v in q] for q in cfg["photos"][k])
    side = min(side_of(b) * zoom * random.uniform(0.82, 1.19), W, im.height) # same scale as the target
    j = lambda: random.uniform(-0.06, 0.06) * side
    cx = min(max((b[0] + b[2]) / 2 - side / 2 + j(), 0), W - side)
    cy = min(max((b[1] + b[3]) / 2 - side / 2 + j(), 0), im.height - side)
    out = im.resize((SIZE, SIZE), Image.LANCZOS, box=(cx, cy, cx + side, cy + side))
    m = random_boxes()
    if random.random() < 0.6:                                                # often hide the head, like the real task
        s, q = SIZE / side, lambda: random.uniform(-12, 12)
        a, t = max(int((head[0] - cx) * s + q()), 0), max(int((head[1] - cy) * s + q()), 0)
        c, d = int((head[2] - cx) * s + q()), int((head[3] - cy) * s + q())
        m = torch.zeros(1, 1, SIZE, SIZE); m[..., t:d, a:c] = 1
    return to_t(out), m, torch.ones(1, 1, SIZE, SIZE)

prev = Image.new("RGB", (6 * 256, 2 * 256))
for k in range(12):
    im, m, _ = sample()
    a = ((im * (m < 0.5))[0].permute(1, 2, 0).numpy() + 1) * 127.5
    prev.paste(Image.fromarray(a.astype(np.uint8)).resize((256, 256)), (k % 6 * 256, k // 6 * 256))
prev.save(FIG / "train_preview.png"); img.save(FIG / "input.png")
print("saved", FIG / "train_preview.png", flush=True)
if "--preview" in sys.argv: sys.exit()

# --- train ---
def train():
    from diffusers import StableDiffusionInpaintPipeline
    from diffusers.utils import convert_state_dict_to_diffusers
    from peft import LoraConfig
    from peft.utils import get_peft_model_state_dict
    pipe = StableDiffusionInpaintPipeline.from_pretrained(MODEL, variant="fp16", dtype=torch.float32)
    vae, unet, te, tok, sched = pipe.vae, pipe.unet, pipe.text_encoder, pipe.tokenizer, pipe.scheduler
    for m in (vae, unet, te): m.requires_grad_(False); m.to(dev)
    unet.add_adapter(LoraConfig(r=RANK, lora_alpha=RANK, init_lora_weights="gaussian",
                                target_modules=["to_q", "to_k", "to_v", "to_out.0"]))
    unet.enable_gradient_checkpointing(); unet.train()
    opt = torch.optim.AdamW([p for p in unet.parameters() if p.requires_grad], lr=LR)

    def embed(s):
        ids = tok(s, padding="max_length", max_length=tok.model_max_length, truncation=True, return_tensors="pt").input_ids
        with torch.no_grad(): return te(ids.to(dev))[0]
    text, empty = embed(PROMPT), embed("")
    sf, avg = vae.config.scaling_factor, []
    for step in range(1, STEPS + 1):
        im, m, keep = (v.to(dev) for v in sample())
        with torch.no_grad():
            lat = vae.encode(im).latent_dist.sample() * sf
            mlat = vae.encode(im * (m < 0.5)).latent_dist.sample() * sf
        m64 = F.interpolate(m, size=lat.shape[-2:])
        w = 1 - F.max_pool2d(1 - keep, SIZE // lat.shape[-1])                # 0 on the real hole, 1 elsewhere
        noise = torch.randn_like(lat)
        t = torch.randint(0, sched.config.num_train_timesteps, (1,), device=dev)
        x = torch.cat([sched.add_noise(lat, noise, t), m64, mlat], dim=1)
        pred = unet(x, t, encoder_hidden_states=empty if random.random() < 0.1 else text).sample
        loss = ((pred - noise) ** 2 * w).sum() / (w.sum() * 4)
        loss.backward(); opt.step(); opt.zero_grad()
        avg.append(loss.item())
        if step % 50 == 0: print(f"step {step}/{STEPS}  avg loss {np.mean(avg[-50:]):.4f}", flush=True)
        if step % 500 == 0 or step == STEPS:
            StableDiffusionInpaintPipeline.save_lora_weights(
                LORA, unet_lora_layers=convert_state_dict_to_diffusers(get_peft_model_state_dict(unet)))
    (LORA / "done").touch(); print("training done", flush=True)

if (LORA / "done").exists(): print("LoRA already trained, going straight to the benchmark")
else: train()
gc.collect()
if dev == "mps": torch.mps.empty_cache()

# --- benchmark ---
import lpips
from diffusers import AutoPipelineForInpainting
from skimage.metrics import peak_signal_noise_ratio as psnr, structural_similarity as ssim
from transformers import AutoImageProcessor, AutoModel
crop = lambda a: np.array(a)[y0:y1, x0:x1]
O = crop(orig)
_load = torch.load
torch.load = lambda *a, **k: _load(*a, **{**k, "weights_only": False})       # lpips ships old-format weights
lp_model = lpips.LPIPS(net="alex", verbose=False); torch.load = _load
proc = AutoImageProcessor.from_pretrained("facebook/dinov2-small")
dino = AutoModel.from_pretrained("facebook/dinov2-small")
def feat(a):
    with torch.no_grad(): return dino(**proc(Image.fromarray(a), return_tensors="pt")).pooler_output
fO = feat(O)
def score(res):
    r = crop(res)
    with torch.no_grad(): lp = lp_model(to_t(O), to_t(r)).item()
    return [psnr(O, r), ssim(O, r, channel_axis=2), lp, F.cosine_similarity(fO, feat(r)).item()]

pipe = AutoPipelineForInpainting.from_pretrained(MODEL, variant="fp16", dtype=torch.float32, safety_checker=None).to(dev)
pipe.set_progress_bar_config(disable=True)
pipe.load_ip_adapter("h94/IP-Adapter", subfolder="models", weight_name="ip-adapter_sd15.bin")

def run(method, prompt, ip_scale):
    pipe.set_ip_adapter_scale(ip_scale); rows = []
    for s in SEEDS:
        res = pipe(prompt=prompt, image=img, mask_image=mask, ip_adapter_image=ref,
                   num_inference_steps=40, generator=torch.manual_seed(s)).images[0]
        res.save(FIG / f"{method}_seed{s}.png"); rows.append(score(res)); print(f"  {method} seed {s} done", flush=True)
    return method, np.array(rows)

results = [run("no_ref", cfg["desc"], 0.0), run("ip_adapter", cfg["desc"], 0.8)]
pipe.load_lora_weights(str(LORA))
results += [run("lora_only", PROMPT, 0.0), run("ip+lora", PROMPT, 0.8)]

lines = [f"{name}", f"{'method':<12}{'PSNR ↑':>16}{'SSIM ↑':>16}{'LPIPS ↓':>16}{'DINO ↑':>16}"]
for method, r in results:
    lines.append(f"{method:<12}" + "".join(f"{a:>10.3f} ±{b:.3f}" for a, b in zip(r.mean(0), r.std(0))))
print("\n" + "\n".join(lines)); (FIG / "results.txt").write_text("\n".join(lines) + "\n", encoding="utf-8")

# rows: reference | input | real photo, then ip_adapter, lora_only, ip+lora (5 seeds each)
grid = Image.new("RGB", (5 * 300, 4 * 300), "white")
for c, im in enumerate([ref, img, orig]): grid.paste(im.resize((300, 300)), (c * 300, 0))
for r, method in enumerate(["ip_adapter", "lora_only", "ip+lora"], 1):
    for c, s in enumerate(SEEDS): grid.paste(Image.open(FIG / f"{method}_seed{s}.png").resize((300, 300)), (c * 300, r * 300))
grid.save(FIG / "grid.png"); print("saved", FIG / "grid.png")
