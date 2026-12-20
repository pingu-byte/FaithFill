import cv2, json
from pathlib import Path
from ultralytics import YOLO

ROOT = Path(__file__).resolve().parent.parent
VIDEO_DIR, FRAME_DIR = ROOT / "data" / "video", ROOT / "data" / "frames"
EVERY_SEC, MIN_CONF, MIN_AREA = 0.1, 0.25, 0.05

def main():
    yolo = YOLO("yolo11n.pt")
    meta = []
    for cls_dir in sorted(p for p in VIDEO_DIR.iterdir() if p.is_dir()):
        cls = cls_dir.name
        (FRAME_DIR / cls).mkdir(parents=True, exist_ok=True)
        for vid in cls_dir.glob("*.MOV"):
            cap = cv2.VideoCapture(str(vid))
            n_total = int(cap.get(cv2.CAP_PROP_FRAME_COUNT))
            step = max(1, int(cap.get(cv2.CAP_PROP_FPS) * EVERY_SEC))
            i = 0
            while True:
                ok, frame = cap.read()
                if not ok: break
                if i % step == 0:
                    H, W = frame.shape[:2]
                    r = yolo(frame, verbose=False, device="mps")[0]
                    best = None   # largest confident box, any label (class-agnostic)
                    for box, conf in zip(r.boxes.xyxy.tolist(), r.boxes.conf.tolist()):
                        area = (box[2] - box[0]) * (box[3] - box[1]) / (H * W)
                        if conf >= MIN_CONF and area >= MIN_AREA and (best is None or area > best[0]):
                            best = (area, box, conf)
                    if best:
                        name = f"{vid.stem}_{i:06d}.jpg"
                        cv2.imwrite(str(FRAME_DIR / cls / name), frame)
                        meta.append({"file": f"{cls}/{name}", "label": cls, "box": best[1],
                                     "conf": best[2], "t": i / max(n_total, 1)})  # t = position in video, for the time split
                i += 1
            cap.release()
        print(cls, sum(m["label"] == cls for m in meta), "frames")
    json.dump(meta, open(FRAME_DIR / "meta.json", "w"), indent=1)

if __name__ == "__main__":
    main()