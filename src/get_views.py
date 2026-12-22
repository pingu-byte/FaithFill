import io, requests
from pathlib import Path
from PIL import Image

OUT = Path(__file__).resolve().parent.parent / "data" / "toy_views"
OUT.mkdir(parents=True, exist_ok=True)
URL = "https://raw.githubusercontent.com/google/dreambooth/main/dataset/monster_toy/"
# crops around the toy. 01.jpg is the office test photo, so it is left out on purpose
CROPS = {"00": (288, 360, 1224, 1296), "02": (144, 263, 1116, 1235),
         "03": (407, 385, 1163, 1141), "04": (126, 137, 1314, 1325)}
for name, box in CROPS.items():
    r = requests.get(URL + name + ".jpg", timeout=60); r.raise_for_status()
    Image.open(io.BytesIO(r.content)).convert("RGB").crop(box).resize((768, 768)).save(OUT / f"{name}.png")
print("saved", len(list(OUT.glob("*.png"))), "photos to", OUT)