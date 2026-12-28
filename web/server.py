import hashlib, re, subprocess, sys, threading, uuid
from pathlib import Path

import uvicorn
from fastapi import FastAPI, File, Form, HTTPException, UploadFile
from fastapi.responses import FileResponse
from PIL import Image, ImageOps

ROOT = Path(__file__).resolve().parent.parent
app = FastAPI()
jobs = {}
one_at_a_time = threading.Lock()


def run_fill(job, photo, reference):
    with one_at_a_time:
        job.update(status="running", stage="Finding the object")
        process = subprocess.Popen(
            [sys.executable, "-u", "src/faithfill.py", "--image", str(photo),
             "--refs", str(reference), "--mode", job["mode"], "--seeds", "3"],
            cwd=ROOT, stdout=subprocess.PIPE, stderr=subprocess.STDOUT,
            text=True, encoding="utf-8", errors="replace")
        # Read what faithfill.py prints, line by line, to follow its progress.
        for line in process.stdout:
            print(line, end="", flush=True)
            step = re.match(r"\s*step (\d+)/(\d+)", line)
            saved = re.search(rf"({job['mode']}_seed\d+\.png)\s*$", line)
            if step:
                job.update(stage="Training", step=int(step[1]), steps=int(step[2]))
            elif "check.png" in line and "saved" in line:
                job.update(stage="Training" if job["mode"] == "faithful" else "Filling")
            elif "LoRA already trained" in line:
                job.update(stage="Filling")
            elif saved:
                job.update(stage="Filling", results=job["results"] + [saved[1]])
            if job["steps"] and job["step"] >= job["steps"]:
                job.update(stage="Filling")
        if process.wait() == 0 and job["results"]:
            job.update(status="done")
        else:
            job.update(status="failed", error="The fill failed. Look at the server terminal.")


@app.post("/api/jobs")
def create(image: UploadFile = File(...), reference: UploadFile = File(...),
           mode: str = Form("fast")):
    if mode not in ("fast", "faithful"):
        raise HTTPException(400, "Unknown mode.")
    # The same two photos always get the same folder, so training can be reused.
    photo_bytes, ref_bytes = image.file.read(), reference.file.read()
    name = "web_" + hashlib.sha1(photo_bytes + b"|" + ref_bytes).hexdigest()[:10]
    folder = ROOT / "data" / "web" / name
    folder.mkdir(parents=True, exist_ok=True)
    photo, ref = folder / f"{name}.png", folder / "reference.png"
    if not ref.exists():
        ImageOps.exif_transpose(Image.open(image.file)).save(photo)
        ImageOps.exif_transpose(Image.open(reference.file)).save(ref)
    job_id = uuid.uuid4().hex[:12]
    job = jobs[job_id] = dict(id=job_id, name=name, mode=mode, status="queued", stage="Waiting",
                              step=0, steps=0, results=[], error=None)
    threading.Thread(target=run_fill, args=(job, photo, ref), daemon=True).start()
    return job


def find(job_id):
    if job_id not in jobs:
        raise HTTPException(404, "The server was restarted, so this fill is gone. Press Fill again.")
    return jobs[job_id]


@app.get("/api/jobs/{job_id}")
def status(job_id: str):
    return find(job_id)


@app.get("/api/jobs/{job_id}/files/{file_name}")
def result(job_id: str, file_name: str):
    job = find(job_id)
    if file_name not in job["results"]:
        raise HTTPException(404, "No such file.")
    return FileResponse(ROOT / "runs" / job["name"] / file_name)


uvicorn.run(app, host="127.0.0.1", port=8000, access_log=False)
