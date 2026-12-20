import cv2, json, numpy as np
from pathlib import Path
from ultralytics import SAM

ROOT = Path(__file__).resolve().parent.parent
FRAME_DIR, OUT_DIR = ROOT / "data" / "frames", ROOT / "data" / "masked"
PAD = 0.10   # keep 10% margin around the object when cropping

def main():
    sam = SAM("sam2.1_b.pt")          # downloads automatically, about 160 MB
    meta = json.load(open(FRAME_DIR / "meta.json"))
    kept = []
    for m in meta:
        img = cv2.imread(str(FRAME_DIR / m["file"]))
        r = sam(img, bboxes=[m["box"]], verbose=False, device="mps")[0]
        if r.masks is None: continue
        mask = r.masks.data[0].cpu().numpy().astype(bool)
        m["mask_frac"] = float(mask.mean())          # handy for spotting bad masks later

        cut = np.where(mask[..., None], img, 0)       # remove background (black)
        x1, y1, x2, y2 = m["box"]; H, W = mask.shape
        px, py = (x2 - x1) * PAD, (y2 - y1) * PAD
        x1, y1 = int(max(0, x1 - px)), int(max(0, y1 - py))
        x2, y2 = int(min(W, x2 + px)), int(min(H, y2 + py))

        out = OUT_DIR / m["file"]
        out.parent.mkdir(parents=True, exist_ok=True)
        cv2.imwrite(str(out), cut[y1:y2, x1:x2])
        kept.append(m)
    json.dump(kept, open(OUT_DIR / "meta.json", "w"), indent=1)
    print(len(kept), "masked frames")

if __name__ == "__main__":
    main()