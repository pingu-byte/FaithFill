import cv2, json, shutil
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
SRC = ROOT / "data" / "uco3d_sample"
OUT = ROOT / "data" / "uco3d_masked"
EVERY, MIN_AREA, PAD = 3, 0.02, 20   # every 3rd frame; skip tiny objects; crop margin (px)

shutil.rmtree(OUT, ignore_errors=True)  # start fresh each run
meta = []
for rgb_path in sorted(SRC.rglob("rgb_video*.mp4")):
    mask_path = rgb_path.with_name(rgb_path.name.replace("rgb_", "mask_"))
    if not mask_path.exists():
        continue
    cls = rgb_path.stem.replace("rgb_", "")          # one video = one object = one class
    (OUT / cls).mkdir(parents=True, exist_ok=True)
    rc, mc = cv2.VideoCapture(str(rgb_path)), cv2.VideoCapture(str(mask_path))
    n = int(rc.get(cv2.CAP_PROP_FRAME_COUNT)); i = kept = 0
    while True:
        ok1, img = rc.read(); ok2, m = mc.read()
        if not (ok1 and ok2): break
        if i % EVERY == 0:
            m = cv2.cvtColor(m, cv2.COLOR_BGR2GRAY)
            if m.shape != img.shape[:2]:
                m = cv2.resize(m, (img.shape[1], img.shape[0]), interpolation=cv2.INTER_NEAREST)
            m = m > 127
            if m.mean() >= MIN_AREA:
                img[~m] = 0                              # black background
                ys, xs = m.nonzero()
                y0, y1 = max(ys.min() - PAD, 0), ys.max() + PAD
                x0, x1 = max(xs.min() - PAD, 0), xs.max() + PAD
                f = f"{cls}/{i:05d}.jpg"
                cv2.imwrite(str(OUT / f), img[y0:y1, x0:x1])   # cropped to the object
                meta.append({"file": f, "label": cls, "t": i / max(n - 1, 1)})
                kept += 1
        i += 1
    print(f"{cls}: kept {kept} frames")

json.dump(meta, open(OUT / "meta.json", "w"))
print(f"total {len(meta)} frames, {len({m['label'] for m in meta})} classes")