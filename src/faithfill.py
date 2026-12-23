"""FaithFill: fill in the hidden part of ANY object, using one other photo of that same object.

  python src/faithfill.py --image photo.jpg --refs other_photo.jpg

--image   photo with something hidden          --refs   one photo of the SAME object with the hidden part
                                               visible, any background (or a folder with several)
--object  optional name, like "plush toy"      --mode   fast (no training) or faithful (trains a LoRA)

Without --object, it looks for the thing that all the photos share. Add a name if check.png shows the wrong thing.

What is hidden? Pick one. With none of them, it looks for transparent pixels, then a black box.
--remove "coffee mug"    a real thing in front of the object: found by name, then cut out with SAM
--box 120,80,300,260     a rectangle, in pixels (x0,y0,x1,y1)
--mask mask.png          your own mask, white = fill in

--part "face"            optional. The practice holes follow the hidden part by themselves, also when the object
                         is turned. If red in check.png misses it, name the part to look for it by name

--preview stops before any slow step and saves check.png. Always look at it first.
--compare-steps          also fill with the LoRA from every 500 steps, to see where it is best
--truth original.jpg scores the results, when you have the un-hidden photo.
Everything is saved in runs/<image name>/. If a box in check.png is wrong, fix it in boxes.json and run again.
"""
import argparse, gc, hashlib, json, random, sys
from pathlib import Path
import cv2, numpy as np, torch, torch.nn.functional as F
from PIL import Image, ImageDraw, ImageOps

ROOT = Path(__file__).resolve().parent.parent
MODEL = "stable-diffusion-v1-5/stable-diffusion-inpainting"
DETECTOR = "IDEA-Research/grounding-dino-tiny"
SIZE, LR, RANK = 512, 1e-4, 8
TRUTH_MATCH = 0.93                                       # below this, --truth is a different photo
MARGIN = 1.5                                             # working square = 1.5x the object
dev = "mps" if torch.backends.mps.is_available() else "cuda" if torch.cuda.is_available() else "cpu"


# ---------- photos and boxes ----------
def load(path):
    im = ImageOps.exif_transpose(Image.open(path))       # phone photos are often stored sideways
    alpha = np.array(im.convert("RGBA"))[..., 3]
    return np.array(im.convert("RGB")), alpha

def load_refs(folder, truth):
    refs = {}
    small = lambda a: cv2.resize(a, (32, 32), interpolation=cv2.INTER_AREA).astype(float)
    for p in [Path(folder)] if Path(folder).is_file() else sorted(Path(folder).iterdir()):
        if p.suffix.lower() in (".heic", ".heif"): print(f"  skipping {p.name}: export it as JPEG first")
        if p.suffix.lower() not in (".jpg", ".jpeg", ".png", ".webp"): continue
        a = load(p)[0]
        if truth is not None and np.abs(small(a) - small(truth)).mean() < 8:
            print(f"  skipping {p.name}: it is the --truth photo, so using it would be cheating"); continue
        refs[p.name] = a
    if not refs: sys.exit(f"No usable photos in {folder}")
    return refs

_detector = None
def candidates(a, words, threshold=0.2):
    """[(score, box)] of everything that matches `words`, best first"""
    global _detector
    if _detector is None:
        from transformers import pipeline
        _detector = pipeline("zero-shot-object-detection", model=DETECTOR, device="cpu")
    k = min(1, 1024 / max(a.shape[:2]))
    a = cv2.resize(a, None, fx=k, fy=k, interpolation=cv2.INTER_AREA)
    found = _detector(Image.fromarray(a), candidate_labels=[words.lower().rstrip(".") + "."], threshold=threshold)
    return sorted(((d["score"], [d["box"][q] / k for q in ("xmin", "ymin", "xmax", "ymax")]) for d in found), reverse=True)

def detect(a, words):
    found = candidates(a, words)
    return found[0][1] if found else None

def find_object(target, hole, refs, words):
    """the same object in every photo: {name: box}, "" is the target. A box scores for how sure the detector is
    and for how much it looks like something in the other photos (DINOv2), so no name is needed"""
    from transformers import AutoImageProcessor, AutoModel
    proc = AutoImageProcessor.from_pretrained("facebook/dinov2-small")
    dino = AutoModel.from_pretrained("facebook/dinov2-small")
    cand, feat = {}, {}
    for n, a in {"": target, **refs}.items():
        cand[n] = candidates(a, words or "object", 0.2 if words else 0.1)[:12]
        if n == "":                                      # the object must touch the hidden area
            near = cv2.dilate(hole, np.ones((9, 9), np.uint8))
            cand[n] = [(s, b) for s, b in cand[n] if near[int(b[1]):int(b[3]), int(b[0]):int(b[2])].any()]
        if not cand[n]: continue
        crops = [Image.fromarray(a[int(b[1]):int(b[3]) + 1, int(b[0]):int(b[2]) + 1]) for _, b in cand[n]]
        with torch.no_grad(): feat[n] = F.normalize(dino(**proc(crops, return_tensors="pt")).pooler_output, dim=1)
    best = {}
    for n in feat:
        alike = [(feat[n] @ feat[o].T).max(1).values for o in feat if o != n]
        total = torch.tensor([s for s, _ in cand[n]]) + (sum(alike) / len(alike) if alike else 0)
        best[n] = [float(v) for v in cand[n][int(total.argmax())][1]]
    return best

def segment(a, box):
    """SAM cut-out of what is in the box, 255 = object. None if SAM finds nothing"""
    from ultralytics import SAM
    r = SAM("sam2.1_b.pt")(a[..., ::-1].copy(), bboxes=[box], verbose=False, device=dev)[0]
    if r.masks is None: return None
    m = cv2.resize(r.masks.data[0].cpu().numpy().astype(np.uint8), a.shape[1::-1], interpolation=cv2.INTER_NEAREST) * 255
    return m if m.any() else None

def find_hole(a, alpha, args):
    """full-size mask, 255 = fill in"""
    H, W = a.shape[:2]
    if args.mask:
        m = np.array(Image.open(args.mask).convert("L").resize((W, H), Image.NEAREST))
        m = (m > 127).astype(np.uint8) * 255
    elif args.box:
        x0, y0, x1, y1 = (int(v) for v in args.box.split(","))
        m = np.zeros((H, W), np.uint8); m[max(y0, 0):max(y1, 0), max(x0, 0):max(x1, 0)] = 255
    elif args.remove:
        b = detect(a, args.remove)
        if b is None: sys.exit(f'Could not find "{args.remove}" in the photo. Try other words, --box or --mask.')
        m = segment(a, b)
        if m is None: sys.exit("SAM found no mask there. Use --box or --mask.")
        # SAM can miss bits like fingernails: close gaps, then grow
        disk = lambda f: cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (2 * max(1, round(f * side_of(bounds(m)))) + 1,) * 2)
        m = cv2.dilate(cv2.morphologyEx(m, cv2.MORPH_CLOSE, disk(0.06)), disk(0.02))
    elif (alpha < 10).mean() > 0.001:
        m = (alpha < 10).astype(np.uint8) * 255
    else:
        n, lab, st, _ = cv2.connectedComponentsWithStats((a.max(axis=2) < 12).astype(np.uint8))
        ok = [i for i in range(1, n) if st[i, 4] > 0.002 * H * W and st[i, 4] > 0.9 * st[i, 2] * st[i, 3]]
        if not ok: sys.exit("No black box found. Say what is hidden with --remove, --box or --mask (see --help).")
        x, y, w, h, _ = st[max(ok, key=lambda i: st[i, 4])]
        m = np.zeros((H, W), np.uint8); m[y:y + h, x:x + w] = 255
    if not m.any(): sys.exit("The hidden area is empty. Check --box or --mask.")
    if m.mean() > 0.9 * 255: sys.exit("Almost the whole photo is marked as hidden. In a mask, white = fill in.")
    return m

def check_truth(image, hole, truth):
    """stop if --truth is a different photo. Compares only the visible part, and allows a small shift or zoom"""
    N, edge = 160, 14
    small = lambda a: cv2.GaussianBlur(cv2.resize(a, (N, N), interpolation=cv2.INTER_AREA), (0, 0), 1.5)
    a, t = small(image)[edge:-edge, edge:-edge], small(truth)
    seen = cv2.dilate(cv2.resize((hole > 0).astype(np.uint8), (N, N), interpolation=cv2.INTER_AREA), np.ones((7, 7), np.uint8)) == 0
    seen = np.repeat(seen[edge:-edge, edge:-edge, None], 3, axis=2).astype(np.float32)
    if seen.mean() < 0.05: print("  note: too little is visible to check that --truth is the same photo"); return
    best = -1
    for zoom in (0.92, 0.96, 1, 1.04, 1.08):
        z = cv2.resize(t, None, fx=zoom, fy=zoom)
        m = cv2.matchTemplate(z.astype(np.float32), a.astype(np.float32), cv2.TM_CCOEFF_NORMED, mask=seen)
        best = max(best, float(np.nan_to_num(m, nan=-1, posinf=-1, neginf=-1).max()))
    print(f"--truth matches the visible part of --image: {best:.2f} (1 = same photo)")
    if best < TRUTH_MATCH:
        sys.exit("STOPPED: --truth looks like a different photo from --image, so the scores would mean nothing.\n"
                 "--truth must be the same photo, with nothing hidden. Check the path, or leave out --truth.")

def bounds(m):
    ys, xs = np.where(m > 0)
    return [int(xs.min()), int(ys.min()), int(xs.max()) + 1, int(ys.max()) + 1]

def whole_object(visible, hole):
    """the detector only sees the visible part, so add the hidden part that is next to it"""
    x0, y0, x1, y1 = visible
    pw, ph = 0.5 * (x1 - x0), 0.5 * (y1 - y0)
    hx0, hy0, hx1, hy1 = hole
    hx0, hy0, hx1, hy1 = max(hx0, x0 - pw), max(hy0, y0 - ph), min(hx1, x1 + pw), min(hy1, y1 + ph)
    if hx0 >= hx1 or hy0 >= hy1: return list(visible)
    return [min(x0, hx0), min(y0, hy0), max(x1, hx1), max(y1, hy1)]

side_of = lambda b: max(b[2] - b[0], b[3] - b[1])

def fit(c, side, n):
    """start of a window of length `side` around c, kept inside 0..n when it fits"""
    return min(max(c - side / 2, 0), n - side) if side <= n else (n - side) / 2

def warp(a, x, y, side, border=cv2.BORDER_REPLICATE):
    """square window at (x, y), resized to SIZE. Anything outside the photo is padded"""
    s = SIZE / side
    if s < 1:                                            # shrink first, so that details don't alias
        a = cv2.resize(a, None, fx=s, fy=s, interpolation=cv2.INTER_AREA); x, y, s = x * s, y * s, 1
    M = np.float32([[s, 0, -x * s], [0, s, -y * s]])
    return cv2.warpAffine(a, M, (SIZE, SIZE), flags=cv2.INTER_CUBIC, borderMode=border)


# ---------- the task: one square crop around the object ----------
class Task:
    def __init__(self, image, hole, refs, boxes):
        H, W = hole.shape
        self.image, self.refs, self.boxes, self.parts = image, refs, boxes["refs"], boxes.get("parts", {})
        self.cutouts = {}                                # SAM masks, only used when there is a single reference
        self.obj, hb = boxes["target"], bounds(hole)
        side = max(MARGIN * side_of(self.obj), 1.15 * side_of(hb))
        u = [min(self.obj[0], hb[0]), min(self.obj[1], hb[1]), max(self.obj[2], hb[2]), max(self.obj[3], hb[3])]
        side = max(side, 1.05 * side_of(u))
        if side > min(H, W): side = max(min(H, W), 1.05 * side_of(u))
        self.side = side
        self.x, self.y = fit((u[0] + u[2]) / 2, side, W), fit((u[1] + u[3]) / 2, side, H)
        self.zoom = side / side_of(self.obj)             # room around the object, copied to the references
        grow = max(3, round(6 * side / SIZE))            # cover the soft edge of the hidden area too
        self.hole_full = cv2.dilate(hole, np.ones((2 * grow + 1,) * 2, np.uint8))
        rough = lambda a, m: cv2.inpaint(a, m, 5, cv2.INPAINT_TELEA)
        self.hole = (warp(self.hole_full, self.x, self.y, side, cv2.BORDER_CONSTANT) > 127).astype(np.uint8) * 255
        crop = warp(image, self.x, self.y, side)
        self.crop = rough(crop, self.hole)               # rough fill, so the black box or occluder is never learned
        inside = warp(np.full((H, W), 255, np.uint8), self.x, self.y, side, cv2.BORDER_CONSTANT) > 250
        self.keep = torch.from_numpy(((self.hole == 0) & inside).astype(np.float32))[None, None]
        self.hole_t = torch.from_numpy(self.hole / 255.0).float()[None, None]

    def ref_window(self, name):
        """square around the object in a reference, at the same scale as the target"""
        b = self.boxes[name]; H, W = self.refs[name].shape[:2]
        side = side_of(b) * self.zoom
        if side > min(H, W): side = max(min(H, W), side_of(b))
        return fit((b[0] + b[2]) / 2, side, W), fit((b[1] + b[3]) / 2, side, H), side

    def ref_view(self, name, jitter=True, cut=False):
        """a reference at the same scale as the target, with the hole moved to the same place on the object"""
        a, b = self.refs[name], self.boxes[name]
        H, W = a.shape[:2]
        r = (lambda lo, hi: random.uniform(lo, hi)) if jitter else (lambda lo, hi: (lo + hi) / 2)
        side = side_of(b) * self.zoom * r(0.82, 1.18)
        if side > min(H, W): side = max(min(H, W), side_of(b))
        x = fit((b[0] + b[2]) / 2 + r(-.06, .06) * side, side, W)
        y = fit((b[1] + b[3]) / 2 + r(-.06, .06) * side, side, H)
        # hole crop pixel -> target photo -> place on the object (or its part) -> reference photo -> crop pixel
        part = self.parts.get(name)
        t, b, j = (bounds(self.hole_full), part, 18) if part else (self.obj, b, 0.1 * SIZE / self.zoom)
        if part: t = [min(max(v, 0), n) for v, n in zip(t, (self.image.shape[1], self.image.shape[0]) * 2)]
        k, g = self.side / SIZE, SIZE / side             # j: without a named part the place is a guess, so vary it more
        sx, sy = (b[2] - b[0]) / (t[2] - t[0]), (b[3] - b[1]) / (t[3] - t[1])
        M = np.float32([[k * sx * g, 0, ((self.x - t[0]) * sx + b[0] - x) * g + r(-j, j)],
                        [0, k * sy * g, ((self.y - t[1]) * sy + b[1] - y) * g + r(-j, j)]])
        m = cv2.warpAffine(self.hole, M, (SIZE, SIZE)) > 127
        view = warp(a, x, y, side)
        if cut: view = np.dstack([view, warp(self.cutouts[name], x, y, side, cv2.BORDER_CONSTANT)])    # 4th channel = object
        return view, m

    def paste(self, res):
        """put the filled hole back into the full-size photo; every other pixel stays as it was"""
        soft = np.clip(cv2.distanceTransform(self.hole, cv2.DIST_L2, 5) / 4, 0, 1).astype(np.float32)
        H, W = self.image.shape[:2]
        s = self.side / SIZE
        M = np.float32([[s, 0, self.x], [0, s, self.y]])
        up = cv2.warpAffine(np.array(res), M, (W, H), flags=cv2.INTER_CUBIC, borderMode=cv2.BORDER_REPLICATE)
        al = (cv2.warpAffine(soft, M, (W, H)) * (self.hole_full > 0))[..., None]
        return Image.fromarray((self.image * (1 - al) + up * al).round().clip(0, 255).astype(np.uint8))


# ---------- where is the hidden part in each reference? ----------
def patch_features(a, dino, grid=37):
    x = cv2.resize(a, (grid * 14, grid * 14), interpolation=cv2.INTER_AREA) / 255.0
    x = (x - np.array([0.485, 0.456, 0.406])) / np.array([0.229, 0.224, 0.225])
    with torch.no_grad():
        f = dino(pixel_values=torch.from_numpy(x).permute(2, 0, 1)[None].float()).last_hidden_state[0, 1:]
    return F.normalize(f, dim=1)

def locate_part(task, grid=37):
    """{name: box of the hidden part in that reference}, from DINOv2 patches.
    The hidden part is the part of the object that looks like nothing visible in the target. What is object and what
    is background? One reference: SAM decides. Several: the object is what the other references have too."""
    alone = len(task.refs) == 1
    if alone and not task.cutouts: return {}
    sure = 0.35 if alone else 0.5                        # a match below this is not trusted
    from transformers import AutoModel
    dino = AutoModel.from_pretrained("facebook/dinov2-small")
    c = SIZE / grid; mid = (np.arange(grid) + 0.5) * c
    inside = lambda b: np.outer((mid > b[1]) & (mid < b[3]), (mid > b[0]) & (mid < b[2]))
    k = SIZE / task.side
    seen = inside([(v - o) * k for v, o in zip(task.obj, (task.x, task.y) * 2)])
    seen &= cv2.resize(task.hole, (grid, grid), interpolation=cv2.INTER_AREA) < 10
    if not seen.any(): return {}
    target = patch_features(task.crop, dino)[torch.from_numpy(seen.ravel())]
    feat, obj, win = {}, {}, {}
    for n in task.refs:
        win[n] = x, y, side = task.ref_window(n)
        feat[n] = patch_features(warp(task.refs[n], x, y, side), dino)
        obj[n] = inside([(v - o) * SIZE / side for v, o in zip(task.boxes[n], (x, y) * 2)])
    best_match = lambda a, b: (a @ b.T).max(1).values
    hb = bounds(task.hole); hw, hh = hb[2] - hb[0], hb[3] - hb[1]
    parts = {}
    for n in task.refs:
        known = best_match(feat[n], target).reshape(grid, grid).numpy()
        if alone:
            cut = warp(task.cutouts[n], *win[n], cv2.BORDER_CONSTANT)
            cut = cv2.resize(cut, (grid, grid), interpolation=cv2.INTER_AREA) > 127
            if not cut.any(): return {}
            heat = np.maximum(1 - known - np.quantile(1 - known[cut], 0.25), 0) * cut
        else:
            others = [best_match(feat[n], feat[o][torch.from_numpy(obj[o].ravel())]) for o in task.refs if o != n]
            heat = np.maximum((sum(others) / len(others)).reshape(grid, grid).numpy() - known, 0) * obj[n]
        # slide a hole-shaped box over the heat map: hot inside, cold outside, not too far from the expected place
        m = task.ref_view(n, jitter=False)[1].astype(np.uint8)
        guess = bounds(m) if m.any() else hb
        gx, gy = (guess[0] + guess[2]) / 2, (guess[1] + guess[3]) / 2
        I, mu, sd = cv2.integral(heat.astype(np.float64)), heat.mean(), heat.std() + 1e-6
        best = (-9, 0, None)
        for zoom in (1, 1.12, 1.25, 1.4, 1.6) if alone else (0.7, 0.8, 0.9, 1, 1.12, 1.25, 1.4, 1.6):
            for narrow in (0.85, 1):                     # a turned object looks narrower
                w, h = max(1, round(hw * zoom * narrow / c)), max(1, round(hh * zoom / c))
                if w >= grid or h >= grid: continue
                total, part = I[h:, w:] - I[:-h, w:] - I[h:, :-w] + I[:-h, :-w], w * h / grid ** 2
                match = (total / grid ** 2 - part * mu) / (sd * np.sqrt(part * (1 - part)))    # correlation, -1 to 1
                ys, xs = np.mgrid[:match.shape[0], :match.shape[1]]
                far = (((xs + w / 2) * c - gx) ** 2 + ((ys + h / 2) * c - gy) ** 2) / (SIZE / task.zoom) ** 2 * (2 if alone else 1)
                i = np.unravel_index((match - far).argmax(), far.shape)
                if match[i] - far[i] > best[0]:
                    best = (match[i] - far[i], match[i], [i[1] * c, i[0] * c, (i[1] + w) * c, (i[0] + h) * c])
        x, y, side = win[n]
        print(f"  hidden part in {n}: match {best[1]:.2f}" + ("" if best[1] >= sure else ", too weak, using the relative place"))
        if best[1] >= sure: parts[n] = [float(v * side / SIZE + o) for v, o in zip(best[2], (x, y) * 2)]
    return parts


# ---------- training samples ----------
to_t = lambda a: torch.from_numpy(np.array(a)).permute(2, 0, 1)[None].float() / 127.5 - 1

def random_boxes():
    m = torch.zeros(1, 1, SIZE, SIZE)
    for _ in range(random.randint(1, 3)):
        w, h = random.randint(80, 220), random.randint(80, 220)
        x, y = random.randint(0, SIZE - w), random.randint(0, SIZE - h)
        m[..., y:y + h, x:x + w] = 1
    return m

def sample(task):
    """returns image, mask (1 = fill in), and where the loss counts"""
    if random.random() < 0.3:                            # visible part of the target photo
        return to_t(task.crop), torch.maximum(random_boxes(), task.hole_t), task.keep
    name = random.choice(list(task.refs))
    a, hole = task.ref_view(name, cut=name in task.cutouts)
    keep = torch.ones(1, 1, SIZE, SIZE)
    if name in task.cutouts: a, hole, keep = vary(task, a, hole)
    m = random_boxes()
    if random.random() < 0.6 and hole.mean() > 0.005:    # often hide the same part, like the real task
        m = torch.from_numpy(hole.astype(np.float32))[None, None]
    return to_t(a), m, keep

def vary(task, a, hole):
    """one photo is easy to memorize, so tilt it, change the light and swap the background. The loss counts only on
    the object, so the LoRA learns the object and not the place where the photo was taken"""
    a, cut = a[..., :3], a[..., 3]
    M = cv2.getRotationMatrix2D((SIZE / 2, SIZE / 2), random.uniform(-12, 12), random.uniform(0.85, 1.15))
    a = cv2.warpAffine(a, M, (SIZE, SIZE), flags=cv2.INTER_CUBIC, borderMode=cv2.BORDER_REPLICATE)
    cut = cv2.warpAffine(cut, M, (SIZE, SIZE))
    hole = cv2.warpAffine(hole.astype(np.uint8), M, (SIZE, SIZE), flags=cv2.INTER_NEAREST) > 0
    a = a.astype(np.float32)
    if random.random() < 0.5:                            # soft colors of the target scene as the new background
        back = cv2.GaussianBlur(task.crop, (0, 0), random.uniform(15, 60)).astype(np.float32)
        if random.random() < 0.5: back = back[:, ::-1]
        al = cv2.GaussianBlur(cut, (0, 0), 1.5)[..., None] / 255.0
        a = a * al + back * (1 - al)
    a = a * random.uniform(0.8, 1.2) * np.float32([random.uniform(0.95, 1.05) for _ in range(3)])
    near = cv2.dilate(cut, np.ones((17, 17), np.uint8)) > 127
    if not near.any(): near[:] = True
    return a.clip(0, 255).astype(np.uint8), hole, torch.from_numpy(near.astype(np.float32))[None, None]

def save_check(task, path):
    """row 1: the target, then each reference with its box and practice hole. rows 2-3: 12 training samples"""
    def tile(a, hole, b=None):
        a = a.copy(); a[hole] = (0.4 * a[hole] + 0.6 * np.array([255, 0, 0])).astype(np.uint8)
        im = Image.fromarray(a)
        if b: ImageDraw.Draw(im).rectangle(b, outline=(0, 255, 0), width=4)
        return im.resize((256, 256))
    k = SIZE / task.side
    box = [(v - o) * k for v, o in zip(task.obj, (task.x, task.y) * 2)]
    top = [tile(warp(task.image, task.x, task.y, task.side), task.hole > 0, box)]
    for n in list(task.refs)[:5]:
        a, m = task.ref_view(n, jitter=False)
        z = task.boxes[n]; x, y, s = task.ref_window(n)
        top.append(tile(a, m, [(v - o) * SIZE / s for v, o in zip(z, (x, y) * 2)]))
    sheet = Image.new("RGB", (6 * 256, 3 * 256), "white")
    for i, im in enumerate(top): sheet.paste(im, (i * 256, 0))
    for i in range(12):
        im, m, _ = sample(task)
        a = ((im * (m < 0.5))[0].permute(1, 2, 0).numpy() + 1) * 127.5
        sheet.paste(Image.fromarray(a.astype(np.uint8)).resize((256, 256)), (i % 6 * 256, (1 + i // 6) * 256))
    sheet.save(path)


# ---------- LoRA training (same recipe as train_final_lora.py) ----------
def train(task, prompt, steps, out):
    from diffusers import StableDiffusionInpaintPipeline
    from diffusers.utils import convert_state_dict_to_diffusers
    from peft import LoraConfig
    from peft.utils import get_peft_model_state_dict
    pipe = StableDiffusionInpaintPipeline.from_pretrained(MODEL, variant="fp16", dtype=torch.float32,
                                                          safety_checker=None)
    vae, unet, te, tok, sched = pipe.vae, pipe.unet, pipe.text_encoder, pipe.tokenizer, pipe.scheduler
    for m in (vae, unet, te): m.requires_grad_(False); m.to(dev)
    unet.add_adapter(LoraConfig(r=RANK, lora_alpha=RANK, init_lora_weights="gaussian",
                                target_modules=["to_q", "to_k", "to_v", "to_out.0"]))
    unet.enable_gradient_checkpointing(); unet.train()
    opt = torch.optim.AdamW([p for p in unet.parameters() if p.requires_grad], lr=LR)

    def embed(s):
        ids = tok(s, padding="max_length", max_length=tok.model_max_length, truncation=True, return_tensors="pt").input_ids
        with torch.no_grad(): return te(ids.to(dev))[0]
    text, empty = embed(prompt), embed("")
    sf, avg = vae.config.scaling_factor, []
    for step in range(1, steps + 1):
        im, m, keep = (v.to(dev) for v in sample(task))
        with torch.no_grad():
            lat = vae.encode(im).latent_dist.sample() * sf
            mlat = vae.encode(im * (m < 0.5)).latent_dist.sample() * sf
        m64 = F.interpolate(m, size=lat.shape[-2:])
        w = 1 - F.max_pool2d(1 - keep, SIZE // lat.shape[-1])                # 0 on the real hole, 1 elsewhere
        noise = torch.randn_like(lat)
        t = torch.randint(0, sched.config.num_train_timesteps, (1,), device=dev)
        x = torch.cat([sched.add_noise(lat, noise, t), m64, mlat], dim=1)
        pred = unet(x, t, encoder_hidden_states=empty if random.random() < 0.1 else text).sample
        loss = ((pred - noise) ** 2 * w).sum() / (w.sum() * 4).clamp(min=1)
        loss.backward(); opt.step(); opt.zero_grad()
        avg.append(loss.item())
        if step % 50 == 0: print(f"step {step}/{steps}  avg loss {np.mean(avg[-50:]):.4f}", flush=True)
        if step % 500 == 0 or step == steps:
            StableDiffusionInpaintPipeline.save_lora_weights(
                out if step == steps else out / f"step{step}",
                unet_lora_layers=convert_state_dict_to_diffusers(get_peft_model_state_dict(unet)))
    del pipe, vae, unet, te, opt; gc.collect()
    if dev == "mps": torch.mps.empty_cache()


# ---------- fill ----------
def fill(task, runs, main_ref, seeds, out):
    """runs: list of (method name, prompt, lora folder or None). Returns {method: [square results]}"""
    from diffusers import AutoPipelineForInpainting
    pipe = AutoPipelineForInpainting.from_pretrained(MODEL, variant="fp16", dtype=torch.float32, safety_checker=None).to(dev)
    pipe.set_progress_bar_config(disable=True)
    pipe.load_ip_adapter("h94/IP-Adapter", subfolder="models", weight_name="ip-adapter_sd15.bin")
    pipe.set_ip_adapter_scale(0.8)
    ref = Image.fromarray(task.ref_view(main_ref, jitter=False)[0])
    results = {}
    for method, prompt, lora in runs:                    # runs without a LoRA must come first
        if lora: pipe.unload_lora_weights(); pipe.load_lora_weights(str(lora))
        results[method] = []
        for s in range(seeds):
            res = pipe(prompt=prompt, image=Image.fromarray(task.crop), mask_image=Image.fromarray(task.hole),
                       ip_adapter_image=ref, num_inference_steps=40, height=SIZE, width=SIZE,
                       generator=torch.manual_seed(s)).images[0]
            results[method].append(res)
            p = out / f"{method}_seed{s}.png"; task.paste(res).save(p); print("  saved", p, flush=True)
    return results


# ---------- scores, only with --truth ----------
def score(task, results, truth, out):
    import lpips
    from skimage.metrics import peak_signal_noise_ratio as psnr, structural_similarity as ssim
    from transformers import AutoImageProcessor, AutoModel
    x0, y0, x1, y1 = bounds(task.hole)
    crop = lambda a: np.array(a)[y0:y1, x0:x1].copy()
    O = crop(warp(truth, task.x, task.y, task.side))
    old = torch.load
    torch.load = lambda *a, **k: old(*a, **{**k, "weights_only": False})     # lpips ships old-format weights
    lp = lpips.LPIPS(net="alex", verbose=False); torch.load = old
    proc = AutoImageProcessor.from_pretrained("facebook/dinov2-small")
    dino = AutoModel.from_pretrained("facebook/dinov2-small")
    def feat(a):
        with torch.no_grad(): return dino(**proc(Image.fromarray(a), return_tensors="pt")).pooler_output
    fO, lines = feat(O), [f"{'method':<12}{'PSNR ↑':>16}{'SSIM ↑':>16}{'LPIPS ↓':>16}{'DINO ↑':>16}"]
    for method, ims in results.items():
        rows = []
        for r in map(crop, ims):
            with torch.no_grad(): d = lp(to_t(O), to_t(r)).item()
            rows.append([psnr(O, r), ssim(O, r, channel_axis=2), d, F.cosine_similarity(fO, feat(r)).item()])
        r = np.array(rows)
        lines.append(f"{method:<12}" + "".join(f"{a:>10.3f} ±{b:.3f}" for a, b in zip(r.mean(0), r.std(0))))
    print("\n" + "\n".join(lines)); (out / "results.txt").write_text("\n".join(lines) + "\n", encoding="utf-8")


def cutouts(refs, boxes):
    """with a single reference, SAM separates the object from its background"""
    if len(refs) != 1: return {}
    n, a = next(iter(refs.items())); m = segment(a, boxes["refs"][n])
    if m is None: print("  WARNING: SAM could not cut out the object, so its background will be learned too")
    return {} if m is None else {n: m}

def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--image", required=True); ap.add_argument("--refs", required=True)
    ap.add_argument("--object"); ap.add_argument("--mode", choices=["fast", "faithful"], default="faithful")
    how = ap.add_mutually_exclusive_group()
    for f in ("--remove", "--box", "--mask"): how.add_argument(f)
    ap.add_argument("--part", help='the hidden part, like "head"')
    ap.add_argument("--main-ref", help="reference shown to IP-Adapter (file name, default: the first one)")
    ap.add_argument("--compare-steps", action="store_true")
    ap.add_argument("--truth"); ap.add_argument("--preview", action="store_true")
    ap.add_argument("--seeds", type=int, default=5); ap.add_argument("--steps", type=int, default=2000)
    args = ap.parse_args()
    random.seed(0); torch.manual_seed(0)

    out = ROOT / "runs" / Path(args.image).stem; out.mkdir(parents=True, exist_ok=True)
    image, alpha = load(args.image)
    truth = load(args.truth)[0] if args.truth else None
    if truth is not None: truth = cv2.resize(truth, image.shape[1::-1], interpolation=cv2.INTER_AREA)
    hole = find_hole(image, alpha, args)
    if truth is not None: check_truth(image, hole, truth)
    refs = load_refs(args.refs, truth)
    if args.main_ref and args.main_ref not in refs: sys.exit(f"--main-ref must be one of: {', '.join(refs)}")

    # boxes are saved, so a wrong one can be fixed by hand. A new photo, hole or object starts over
    key = hashlib.sha1(b"v3" + image.tobytes() + hole.tobytes() + ((args.object or "") + "|" + (args.part or "")).encode()
                       + b"".join(n.encode() + a.tobytes() for n, a in refs.items())).hexdigest()[:12]
    bf = out / "boxes.json"
    boxes = json.loads(bf.read_text()) if bf.exists() else {}
    if boxes.get("key") != key:
        print(f"finding {args.object or 'the object'} in {len(refs) + 1} photos", flush=True)
        k = min(1, 1024 / max(hole.shape))               # a smaller copy is enough here, and much faster
        a, m = (cv2.resize(v, None, fx=k, fy=k, interpolation=cv2.INTER_AREA) for v in (image, hole))
        m = (m > 0).astype(np.uint8) * 255
        found = find_object(cv2.inpaint(a, m, 5, cv2.INPAINT_TELEA), m, refs, args.object)
        vis = [v / k for v in found[""]] if "" in found else None
        hb = bounds(hole)
        if vis is None:
            print("  WARNING: object not found in --image, guessing from the hidden area. Check boxes.json")
            w, h = hb[2] - hb[0], hb[3] - hb[1]
            vis = [max(hb[0] - w / 2, 0), max(hb[1] - h / 2, 0),
                   min(hb[2] + w / 2, image.shape[1]), min(hb[3] + h / 2, image.shape[0])]
        boxes = {"key": key, "target": whole_object(vis, hb), "refs": {}, "parts": {}}
        for n, a in refs.items():
            b = found.get(n)
            if b is None: print(f"  WARNING: object not found in {n}, leaving it out")
            else: boxes["refs"][n] = b
            if b is None or not args.part: continue
            x0, y0 = int(b[0]), int(b[1])                # look for the part inside the object only
            area = lambda v: (v[2] - v[0]) * (v[3] - v[1])
            found_part = [v for _, v in candidates(a[y0:int(b[3]), x0:int(b[2])], args.part) if area(v) < 0.6 * area(b)]
            q = found_part[0] if found_part else None    # a "part" as big as the object is the object itself
            if q is None: print(f'  "{args.part}" not found in {n}, using the relative place instead')
            else: boxes["parts"][n] = [q[0] + x0, q[1] + y0, q[2] + x0, q[3] + y0]
        found_refs = {n: a for n, a in refs.items() if n in boxes["refs"]}
        if found_refs and not args.part:
            task = Task(image, hole, found_refs, boxes); task.cutouts = cutouts(found_refs, boxes)
            boxes["parts"] = locate_part(task)
        bf.write_text(json.dumps(boxes, indent=1))
    refs = {n: a for n, a in refs.items() if n in boxes["refs"]}
    if not refs: sys.exit('The object was not found in any reference. Try --object with simple words, like "toy" or "bag".')
    task = Task(image, hole, refs, boxes); task.cutouts = cutouts(refs, boxes)
    save_check(task, out / "check.png"); print("saved", out / "check.png", "(look at it before a long run)", flush=True)
    if args.preview: return

    desc, prompt = f"a photo of a {args.object}" if args.object else "a photo", f"a photo of sks {args.object or 'object'}"
    runs = [("fast", desc, None)] if args.mode == "fast" or truth is not None else []
    if args.mode == "faithful":
        used = hashlib.sha1(("v3" + json.dumps(boxes, sort_keys=True) + prompt + str(args.steps)).encode()).hexdigest()[:12]
        lora = out / f"lora_{used}"                      # reused only for the same photos, boxes and settings
        if (lora / "pytorch_lora_weights.safetensors").exists(): print("LoRA already trained for this photo")
        else: train(task, prompt, args.steps, lora)
        if args.compare_steps:
            early = sorted(lora.glob("step*"), key=lambda d: int(d.name[4:]))
            runs += [(f"lora{d.name[4:]}", prompt, d) for d in early]
        runs.append(("faithful", prompt, lora))
    main_ref = args.main_ref if args.main_ref in refs else next(iter(refs))
    results = fill(task, runs, main_ref, args.seeds, out)

    # rows: reference | input | (truth), then one row per method
    n = max(args.seeds, 3); grid = Image.new("RGB", (n * 300, (1 + len(results)) * 300), "white")
    shown = warp(image, task.x, task.y, task.side)
    top = [task.ref_view(main_ref, jitter=False)[0], shown] + ([warp(truth, task.x, task.y, task.side)] if truth is not None else [])
    for c, a in enumerate(top): grid.paste(Image.fromarray(a).resize((300, 300)), (c * 300, 0))
    for r, ims in enumerate(results.values(), 1):
        for c, im in enumerate(ims): grid.paste(im.resize((300, 300)), (c * 300, r * 300))
    grid.save(out / "grid.png"); print("saved", out / "grid.png")
    if truth is not None: score(task, results, truth, out)


if __name__ == "__main__":
    main()
