from pathlib import Path
from huggingface_hub import snapshot_download

ROOT = Path(__file__).resolve().parent.parent
OUT = ROOT / "data" / "uco3d_sample"

snapshot_download(repo_id="Voxel51/uco3d", repo_type="dataset", local_dir=OUT)

rgb = sorted(OUT.rglob("rgb_video*.mp4"))
masks = sorted(OUT.rglob("mask_video*.mp4"))
print(f"{len(rgb)} RGB videos, {len(masks)} mask videos in {OUT}")