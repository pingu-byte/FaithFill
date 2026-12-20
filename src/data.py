# src/data.py
import random
from collections import defaultdict
from torch.utils.data import ConcatDataset, Subset, DataLoader
from torchvision import datasets, transforms as T

MEAN, STD = [0.485, 0.456, 0.406], [0.229, 0.224, 0.225]
train_tf = T.Compose([T.RandomResizedCrop(224, scale=(0.7, 1.0)), T.RandomHorizontalFlip(),
                      T.ColorJitter(0.2, 0.2, 0.2), T.ToTensor(), T.Normalize(MEAN, STD)])
val_tf = T.Compose([T.Resize(256), T.CenterCrop(224), T.ToTensor(), T.Normalize(MEAN, STD)])

def stratified_split(labels, num_classes, frac=0.8, seed=42):
    rng, by_class = random.Random(seed), defaultdict(list)
    for i, y in enumerate(labels):
        if y < num_classes:
            by_class[y].append(i)
    tr, va = [], []
    for idxs in by_class.values():
        rng.shuffle(idxs); cut = int(frac * len(idxs))
        tr += idxs[:cut]; va += idxs[cut:]
    return tr, va

def get_pet_loaders(root="data", num_classes=20, batch_size=64):
    load = lambda tf: ConcatDataset([datasets.OxfordIIITPet(root, split=s, download=True, transform=tf)
                                     for s in ("trainval", "test")])
    tr_ds, va_ds = load(train_tf), load(val_tf)
    labels = [l for d in tr_ds.datasets for l in d._labels]
    tr, va = stratified_split(labels, num_classes)
    return (DataLoader(Subset(tr_ds, tr), batch_size, shuffle=True),
            DataLoader(Subset(va_ds, va), batch_size))