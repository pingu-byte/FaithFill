# src/data.py
import json
from pathlib import Path
from PIL import Image
from torch.utils.data import Dataset, DataLoader
from torchvision import transforms as T

ROOT = Path(__file__).resolve().parent.parent
# MASKED_DIR = ROOT / "data" / "masked"
MASKED_DIR = ROOT / "data" / "uco3d_masked"
MEAN, STD = [0.485, 0.456, 0.406], [0.229, 0.224, 0.225]

train_tf = T.Compose([T.Resize((256, 256)), T.RandomResizedCrop(224, scale=(0.7, 1.0)),
                      T.RandomHorizontalFlip(), T.ColorJitter(0.3, 0.3, 0.3),
                      T.ToTensor(), T.Normalize(MEAN, STD)])
val_tf = T.Compose([T.Resize((224, 224)), T.ToTensor(), T.Normalize(MEAN, STD)])

class FrameDataset(Dataset):
    def __init__(self, items, classes, tf):
        self.items, self.tf = items, tf
        self.idx = {c: i for i, c in enumerate(classes)}
    def __len__(self):
        return len(self.items)
    def __getitem__(self, i):
        m = self.items[i]
        img = Image.open(MASKED_DIR / m["file"]).convert("RGB")
        return self.tf(img), self.idx[m["label"]]

def time_split(meta, n_chunks=10, val_chunks=(2, 7), gap=1):
    """Cut each video into 10 time chunks; 2 whole chunks go to val.
    Chunks within `gap` of a val chunk are dropped, so val angles are
    far from any training frame (no near-duplicate leakage)."""
    skip = {c + d for c in val_chunks for d in range(-gap, gap + 1)} - set(val_chunks)
    train, val = [], []
    for m in meta:
        chunk = min(int(m["t"] * n_chunks), n_chunks - 1)
        if chunk in val_chunks:
            val.append(m)
        elif chunk not in skip:
            train.append(m)
    return train, val

def get_frame_loaders(batch_size=64):
    meta = json.load(open(MASKED_DIR / "meta.json"))
    classes = sorted({m["label"] for m in meta})
    train, val = time_split(meta)
    print(f"{len(classes)} classes | {len(train)} train / {len(val)} val")
    return (DataLoader(FrameDataset(train, classes, train_tf), batch_size, shuffle=True),
            DataLoader(FrameDataset(val, classes, val_tf), batch_size),
            classes)

from torchvision.datasets import FGVCAircraft

def get_aircraft_loaders(batch_size=32):
    tr = FGVCAircraft(ROOT / "data", split="trainval", download=True, transform=train_tf)
    va = FGVCAircraft(ROOT / "data", split="test",     download=True, transform=val_tf)
    return (DataLoader(tr, batch_size, shuffle=True,  num_workers=0),
            DataLoader(va, batch_size, shuffle=False, num_workers=0),
            tr.classes)