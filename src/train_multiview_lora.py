import sys, random, torch, torch.nn.functional as F
from pathlib import Path
from PIL import Image
import torchvision.transforms as T
from diffusers import StableDiffusionInpaintPipeline
from diffusers.utils import convert_state_dict_to_diffusers
from peft import LoraConfig
from peft.utils import get_peft_model_state_dict

ROOT = Path(__file__).resolve().parent.parent
OUT = ROOT / "lora_toy_multi"
MODEL = "stable-diffusion-v1-5/stable-diffusion-inpainting"
PROMPT = "a photo of sks plush toy"          # "sks" = a made-up word for YOUR toy
STEPS, LR, RANK, SIZE = 500, 1e-4, 8, 512
dev = "mps"

pipe = StableDiffusionInpaintPipeline.from_pretrained(MODEL, variant="fp16", dtype=torch.float32)
vae, unet, te, tok, sched = pipe.vae, pipe.unet, pipe.text_encoder, pipe.tokenizer, pipe.scheduler
for m in (vae, unet, te): m.requires_grad_(False); m.to(dev)

unet.add_adapter(LoraConfig(r=RANK, lora_alpha=RANK, init_lora_weights="gaussian",
                            target_modules=["to_q", "to_k", "to_v", "to_out.0"]))
unet.enable_gradient_checkpointing(); unet.train()
params = [p for p in unet.parameters() if p.requires_grad]
print(f"LoRA weights: {sum(p.numel() for p in params):,}")
opt = torch.optim.AdamW(params, lr=LR)

with torch.no_grad():
    ids = tok(PROMPT, padding="max_length", max_length=tok.model_max_length, return_tensors="pt").input_ids
    text = te(ids.to(dev))[0]

refs = [Image.open(p).convert("RGB") for p in sorted(Path(sys.argv[1]).glob("*.png"))]
aug = T.Compose([T.RandomResizedCrop(SIZE, scale=(0.5, 1.0)), T.RandomHorizontalFlip(),
                 T.ToTensor(), T.Normalize([0.5] * 3, [0.5] * 3)])

def random_mask():
    m = torch.zeros(1, 1, SIZE, SIZE)
    for _ in range(random.randint(1, 3)):          # 1 to 3 random boxes
        w, h = random.randint(64, 320), random.randint(64, 320)
        x, y = random.randint(0, SIZE - w), random.randint(0, SIZE - h)
        m[..., y:y + h, x:x + w] = 1
    return m

sf = vae.config.scaling_factor
for step in range(1, STEPS + 1):
    img = aug(random.choice(refs))[None].to(dev); mask = random_mask().to(dev)  
    with torch.no_grad():
        lat = vae.encode(img).latent_dist.sample() * sf
        mlat = vae.encode(img * (mask < 0.5)).latent_dist.sample() * sf
    m64 = F.interpolate(mask, size=lat.shape[-2:])
    noise = torch.randn_like(lat)
    t = torch.randint(0, sched.config.num_train_timesteps, (1,), device=dev)
    x = torch.cat([sched.add_noise(lat, noise, t), m64, mlat], dim=1)   # 9 input channels
    loss = F.mse_loss(unet(x, t, encoder_hidden_states=text).sample, noise)
    loss.backward(); opt.step(); opt.zero_grad()
    if step % 25 == 0: print(f"step {step}/{STEPS}  loss {loss.item():.4f}")

OUT.mkdir(exist_ok=True)
StableDiffusionInpaintPipeline.save_lora_weights(
    OUT, unet_lora_layers=convert_state_dict_to_diffusers(get_peft_model_state_dict(unet)))
print("saved LoRA to", OUT)