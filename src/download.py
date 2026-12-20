import urllib.request
from pathlib import Path

BASE = "https://storage.googleapis.com/objectron"
INDEX = "https://raw.githubusercontent.com/google-research-datasets/Objectron/master/index/{}_annotations_train"
# PLAN = {"cup": 3, "shoe": 3, "bottle": 3, "book": 3, "camera": 3, "laptop": 3, "cereal_box": 2}  # = 20
PLAN = {"cup": 20}

ROOT = Path(__file__).resolve().parent.parent      # src/ → FaithFill/
VIDEO_DIR = ROOT / "data" / "video"

for cat, n in PLAN.items():
    ids = urllib.request.urlopen(INDEX.format(cat)).read().decode().split()[:n]
    for k, vid_id in enumerate(ids):                 # e.g. "cup/batch-39/17"
        out = VIDEO_DIR / f"{cat}_{k}" / "video.MOV"
        out.parent.mkdir(parents=True, exist_ok=True)
        if not out.exists():
            urllib.request.urlretrieve(f"{BASE}/videos/{vid_id}/video.MOV", out)
        print("ok", out, vid_id)