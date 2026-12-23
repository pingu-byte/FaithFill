# FaithFill

![FaithFill screenshot](images/LoRA_pipeline_overview.png)

## Reference-Based Inpainting with LoRA

**Goal:** fill in a hidden part of an object so it looks like *that specific object*, not a generic one.

![Inpainting results across 5 seeds](images/final_grid.png)

*Each column is a different seed. **Top:** IP-Adapter. **Middle:** final LoRA only. **Bottom:** IP-Adapter + final LoRA.*

### First Results

Mean over 5 seeds, scored only on the filled-in region.

| Method | DINOv2 ↑ | LPIPS ↓ | SSIM ↑ | PSNR ↑ |
|---|---|---|---|---|
| No reference | 0.474 | 0.690 | **0.336** | **10.79** |
| IP-Adapter | 0.591 | **0.642** | 0.299 | 9.87 |
| IP-Adapter + LoRA (1 photo) | 0.525 | **0.642** | 0.248 | 9.73 |
| IP-Adapter + LoRA (4 photos) | 0.404 | 0.678 | 0.210 | 8.68 |
| Final LoRA only | 0.632 | 0.731 | 0.271 | 10.12 |
| **IP-Adapter + final LoRA** | **0.647** | 0.703 | 0.255 | 10.34 |

The final LoRA restored the toy's raised eyes and toothed mouth in all 5 seeds. IP-Adapter alone never produced the mouth.

### What made it work

Going from 1 to 4 training photos made results *worse*: the model filled the hole with an oversized black patch. Looking at the outputs led to a new training setup, inspired by [RealFill](https://arxiv.org/abs/2309.16668):

- **Head-focused masks** that match the real task, instead of only random boxes
- **Matched scale**, so the toy is about the same size as in the target photo
- **Target-aware training** on the visible part of the target, with the hidden area excluded from the loss
- **Longer training**: 2,000 steps instead of 500

These were changed together, so their individual effects weren't measured.

**Setup:** Stable Diffusion 1.5 Inpainting, rank-8 LoRA (1.6M trainable weights), trained on an Apple M3.

### Limitations

- One object and 5 seeds. The DINOv2 gain over IP-Adapter (+0.056) is close to the seed-to-seed spread (about ±0.05).
- The final LoRA learns from 4 photos plus the visible part of the target, while IP-Adapter sees 1 reference.
- LPIPS and SSIM are worse than IP-Adapter: the right features appear, but they don't line up exactly with the original.
- The training setup was refined on this same object, so it still needs testing on others.

### Reproduce

Photos are from the [DreamBooth dataset](https://github.com/google/dreambooth) (`monster_toy`).

### Second Results: one reference photo

| Object | Method | PSNR ↑ | SSIM ↑ | LPIPS ↓ | DINO ↑ |
|---|---|---|---|---|---|
| Red toy | IP-Adapter | 10.69 | 0.260 | 0.621 | 0.660 |
| Red toy | LoRA | 11.05 | 0.289 | 0.537 | 0.715 |
| Sloth | IP-Adapter | 11.03 | 0.151 | 0.429 | 0.861 |
| Sloth | LoRA | 11.82 | 0.171 | 0.331 | 0.796 |
| Robot | IP-Adapter | 10.02 | 0.154 | 0.489 | 0.618 |
| Robot | LoRA | 9.98 | 0.156 | 0.419 | 0.821 |
| **Average** | IP-Adapter | 10.58 | 0.188 | 0.513 | 0.713 |
| **Average** | LoRA | 10.95 | 0.205 | 0.429 | 0.777 |

Average of 5 seeds per object. The LoRA wins on LPIPS for all three objects and on DINO for two of three.

Limitations: tested on three toys only, and the automatic hole placement was tuned on these same objects.
The red toy ran without a text description. The LoRA trains for about an hour per object, can miss details
at the edges (the robot's ears, the sloth's brown fur), and tends to copy the pose from the reference photo.
