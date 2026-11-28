import os
import json
import base64

import cv2
import numpy as np
import onnxruntime as ort
from fastapi import FastAPI, File, UploadFile, HTTPException
from fastapi.responses import FileResponse, Response
from fastapi.staticfiles import StaticFiles

BASE = os.path.dirname(os.path.abspath(__file__))
CFG = json.load(open(os.path.join(BASE, "config.json")))
CLASSES = CFG["classes"]          # class index i+1 -> CLASSES[i]; 0 = background
S = CFG["img_size"]               # model input size (512)
MAX_SIDE = 1024                   # large photos are downscaled for speed
MIN_AREA_FRAC = 0.0005            # ignore specks smaller than 0.05% of the image
PALETTE = np.array([[0, 0, 0], [230, 25, 75], [60, 180, 75], [255, 225, 25],
                    [0, 130, 200], [245, 130, 48], [145, 30, 180]], np.uint8)

providers = [p for p in ("CUDAExecutionProvider", "CPUExecutionProvider") if p in ort.get_available_providers()]
session = ort.InferenceSession(os.path.join(BASE, "car_damage_unet.onnx"), providers=providers)
INPUT_NAME = session.get_inputs()[0].name

app = FastAPI(
    title="Car Damage Detection API",
    description="U-Net (ResNet34, transfer learning) trained on CarDD. Upload a car photo to get damage masks.",
    version="1.0",
)

app.mount("/static", StaticFiles(directory=os.path.join(BASE, "static")), name="static")


def decode_image(raw: bytes) -> np.ndarray:
    arr = cv2.imdecode(np.frombuffer(raw, np.uint8), cv2.IMREAD_COLOR)
    if arr is None:
        raise HTTPException(status_code=400, detail="Could not read the uploaded file as an image.")
    img = cv2.cvtColor(arr, cv2.COLOR_BGR2RGB)
    h, w = img.shape[:2]
    if max(h, w) > MAX_SIDE:
        k = MAX_SIDE / max(h, w)
        img = cv2.resize(img, (int(w * k), int(h * k)), interpolation=cv2.INTER_AREA)
    return img


def segment(img: np.ndarray):
    """Returns (class-index mask HxW, probabilities CxHxW) at the image's own resolution."""
    h, w = img.shape[:2]
    x = cv2.resize(img, (S, S), interpolation=cv2.INTER_LINEAR).astype(np.float32) / 255.0
    x = np.ascontiguousarray(x.transpose(2, 0, 1)[None])                 # (1,3,S,S), RGB in [0,1]
    probs = session.run(None, {INPUT_NAME: x})[0][0]                      # (C,S,S)
    probs = cv2.resize(probs.transpose(1, 2, 0), (w, h), interpolation=cv2.INTER_LINEAR).transpose(2, 0, 1)
    return probs.argmax(0), probs


def find_damages(pred, probs):
    h, w = pred.shape
    min_area = max(30, int(MIN_AREA_FRAC * h * w))
    damages = []
    for c in range(1, len(CLASSES) + 1):
        n, lab, stats, _ = cv2.connectedComponentsWithStats((pred == c).astype(np.uint8))
        for k in range(1, n):
            x, y, bw, bh, area = stats[k]
            if area < min_area:
                continue
            damages.append({
                "type": CLASSES[c - 1],
                "confidence": round(float(probs[c][lab == k].mean()), 4),
                "area_percent": round(100.0 * float(area) / (h * w), 3),
                "bbox": {"x": int(x), "y": int(y), "width": int(bw), "height": int(bh)},
            })
    damages.sort(key=lambda d: -d["area_percent"])
    return damages


def make_overlay(img, pred, alpha=0.5):
    out = img.astype(np.float32).copy()
    m = pred > 0
    out[m] = (1 - alpha) * out[m] + alpha * PALETTE[pred][m]
    return np.clip(out, 0, 255).astype(np.uint8)


def to_png(img_rgb) -> bytes:
    ok, buf = cv2.imencode(".png", cv2.cvtColor(img_rgb, cv2.COLOR_RGB2BGR))
    return buf.tobytes()


@app.get("/")
def root():
    return FileResponse(os.path.join(BASE, "static", "index.html"))


@app.get("/health")
def health():
    return {"status": "ok", "provider": providers[0]}


@app.post("/predict")
async def predict(file: UploadFile = File(...), return_mask: bool = False):
    """Detected damages as JSON (type, confidence, area %, bounding box).
    Add ?return_mask=true to also receive the overlay image as a base64 PNG."""
    img = decode_image(await file.read())
    pred, probs = segment(img)
    damages = find_damages(pred, probs)
    area_by_type = {}
    for d in damages:
        area_by_type[d["type"]] = round(area_by_type.get(d["type"], 0) + d["area_percent"], 3)
    resp = {
        "image": {"width": int(img.shape[1]), "height": int(img.shape[0])},
        "damage_detected": len(damages) > 0,
        "num_damages": len(damages),
        "total_damaged_area_percent": round(100.0 * float((pred > 0).mean()), 3),
        "area_percent_by_type": area_by_type,
        "damages": damages,
    }
    if return_mask:
        resp["overlay_png_base64"] = base64.b64encode(to_png(make_overlay(img, pred))).decode()
    return resp


@app.post("/predict/overlay")
async def predict_overlay(file: UploadFile = File(...)):
    """The photo with damage masks drawn on it (PNG)."""
    img = decode_image(await file.read())
    pred, _ = segment(img)
    return Response(content=to_png(make_overlay(img, pred)), media_type="image/png")


@app.post("/predict/mask")
async def predict_mask(file: UploadFile = File(...)):
    """Raw class-index mask as a grayscale PNG (0 = background, 1..6 = damage class)."""
    img = decode_image(await file.read())
    pred, _ = segment(img)
    ok, buf = cv2.imencode(".png", pred.astype(np.uint8))
    return Response(content=buf.tobytes(), media_type="image/png")