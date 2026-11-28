# 🚗 CarCheck AI

<div align="center">

**AI-powered vehicle damage detection and visual assessment**

[![Python](https://img.shields.io/badge/Python-3.14+-3776AB?logo=python&logoColor=white)](https://www.python.org/)
[![FastAPI](https://img.shields.io/badge/FastAPI-009688?logo=fastapi&logoColor=white)](https://fastapi.tiangolo.com/)
[![ONNX Runtime](https://img.shields.io/badge/ONNX_Runtime-Inference-005CED?logo=onnx&logoColor=white)](https://onnxruntime.ai/)
[![OpenCV](https://img.shields.io/badge/OpenCV-Computer_Vision-5C3EE8?logo=opencv&logoColor=white)](https://opencv.org/)
[![License](https://img.shields.io/badge/License-TBD-lightgrey)](#-license)

Upload a vehicle image and receive a pixel-level damage map, detected damage regions, bounding boxes, confidence scores, and damaged-area estimates through a modern web interface or REST API.

</div>

---

## ✨ Features

- 🖼️ **Web-based image upload** — drag-and-drop or file browsing
- 🔍 **Six damage categories** — dent, scratch, crack, glass shatter, lamp broken, and tire flat
- 🎨 **Visual overlay** — detected regions displayed in a color-coded PNG
- 📦 **Connected component detection** — noise reduction and structured finding results
- 📊 **Area analysis** — total damaged area and percentage for each damage type
- 🎯 **Model confidence** — average class probability reported for each detected region
- ⚡ **ONNX acceleration** — automatically selects CUDA when available, otherwise CPU
- 🧩 **REST and web interfaces** — use the app directly or integrate it with `/predict`
- 🩺 **Health endpoint** — verify server and inference-provider status

---

## 🏗️ Architecture

```mermaid
flowchart LR
    U[User / Client] -->|JPEG, PNG, or WEBP| W[Browser UI]
    W -->|multipart POST /predict| A[FastAPI Application]
    C[REST Client] -->|POST /predict| A

    A --> D[Image Decode]
    D --> R[Resize / Normalization]
    R --> O[ONNX Runtime]

    subgraph M[Deep Learning Model]
        O --> N[U-Net]
        N --> E[ResNet34 Encoder]
        E --> P[Class Probability Maps]
    end

    P --> S[Resize to Original Resolution]
    S --> X[Argmax Class Mask]
    X --> CC[Connected Components]
    CC --> F[Filter Small Regions]
    F --> J[JSON Findings]
    F --> V[Overlay / Mask PNG]

    J --> A
    V --> A
    A --> W
    A --> C
```

### Processing pipeline

1. **Decode:** OpenCV reads the uploaded image and converts BGR to RGB.
2. **Downscale:** Images larger than `1024 × 1024` are proportionally resized for faster processing.
3. **Preprocess:** The image is resized to `512 × 512`, normalized to `[0, 1]`, and converted to NCHW format.
4. **Infer:** ONNX Runtime runs the U-Net segmentation model.
5. **Post-process:** Probabilities are restored to the original image resolution and converted into a class-index mask.
6. **Analyze:** Small connected regions are removed and remaining regions become findings.
7. **Respond:** FastAPI returns JSON, an overlay PNG, or a raw mask PNG.

---

## 🧠 Model

| Property | Value |
|---|---|
| Architecture | U-Net |
| Encoder | ResNet34 |
| Training approach | Transfer learning |
| Training dataset | CarDD |
| Input size | `512 × 512` |
| Maximum processing side | `1024` pixels |
| Test mean IoU | `0.4593` |
| Test mean average precision | `0.2643` |

### Damage classes

| Class ID | Class name | Overlay color |
|---:|---|---|
| 1 | Dent | ![#e6194b](https://img.shields.io/badge/-Red-e6194b) |
| 2 | Scratch | ![#3cb44b](https://img.shields.io/badge/-Green-3cb44b) |
| 3 | Crack | ![#ffe119](https://img.shields.io/badge/-Yellow-ffe119) |
| 4 | Glass shatter | ![#0082c8](https://img.shields.io/badge/-Blue-0082c8) |
| 5 | Lamp broken | ![#f58231](https://img.shields.io/badge/-Orange-f58231) |
| 6 | Tire flat | ![#911eb4](https://img.shields.io/badge/-Purple-911eb4) |

> ⚠️ This model is an experimental decision-support tool. Predictions are not a substitute for inspection by a qualified mechanic or damage assessor.

---

## 📁 Project structure

```text
Ai-Project/
├── app.py                       # FastAPI application and inference pipeline
├── config.json                  # Classes, input size, encoder, and metrics
├── pyproject.toml               # Python project metadata
├── car_damage_unet.onnx         # ONNX segmentation model
├── car_damage_unet_weights.pth  # PyTorch model weights
├── README.md                    # Project documentation
├── static/
│   ├── index.html               # Web interface
│   ├── app.js                   # Upload and result rendering
│   ├── styles.css               # Application styling
│   └── commnad.md               # Existing local run command
└── src/
    └── ai_project/
        └── __init__.py          # Package entry point
```

---

## 🚀 Getting started

### Prerequisites

- **Python 3.14 or newer**
- **PowerShell** or another command-line terminal
- A local copy of `car_damage_unet.onnx`
- GPU support is optional; CPU inference is fully supported

### 1. Clone the repository

```powershell
git clone <your-repository-url>
cd Ai-Project
```

### 2. Create and activate a virtual environment

```powershell
python -m venv .venv
.\.venv\Scripts\Activate.ps1
```

If PowerShell blocks the activation script:

```powershell
Set-ExecutionPolicy -Scope Process -ExecutionPolicy Bypass
.\.venv\Scripts\Activate.ps1
```

### 3. Install runtime dependencies

```powershell
python -m pip install --upgrade pip
python -m pip install fastapi uvicorn[standard] python-multipart opencv-python-headless numpy onnxruntime
```

For NVIDIA GPU acceleration, install the ONNX Runtime build appropriate for your GPU stack instead of the standard CPU package:

```powershell
python -m pip install onnxruntime-gpu
```

### 4. Start the server

```powershell
python -m uvicorn app:app --reload
```

Open:

- **Web app:** http://127.0.0.1:8000
- **Swagger documentation:** http://127.0.0.1:8000/docs
- **ReDoc:** http://127.0.0.1:8000/redoc
- **Health:** http://127.0.0.1:8000/health

The reload server defaults to `127.0.0.1:8000`.

---

## 🌐 API reference

### `GET /health`

Checks whether the API and model session are available.

```json
{
  "status": "ok",
  "provider": "CPUExecutionProvider"
}
```

### `GET /`

Serves the CarCheck AI web interface.

### `POST /predict`

Analyzes an uploaded image and returns structured findings.

**Content-Type:** `multipart/form-data`

| Field | Type | Required | Description |
|---|---|---:|---|
| `file` | file | Yes | JPEG, PNG, or WEBP image |
| `return_mask` | boolean | No | Include a base64 PNG overlay |

Example:

```powershell
curl.exe -X POST "http://127.0.0.1:8000/predict?return_mask=true" `
  -F "file=@C:\path\to\car.jpg"
```

Example response:

```json
{
  "image": {
    "width": 1024,
    "height": 683
  },
  "damage_detected": true,
  "num_damages": 2,
  "total_damaged_area_percent": 4.261,
  "area_percent_by_type": {
    "scratch": 2.81,
    "dent": 1.451
  },
  "damages": [
    {
      "type": "scratch",
      "confidence": 0.8321,
      "area_percent": 2.81,
      "bbox": {
        "x": 251,
        "y": 188,
        "width": 430,
        "height": 92
      }
    }
  ],
  "overlay_png_base64": "..."
}
```

### `POST /predict/overlay`

Returns the original image with a semi-transparent damage overlay as `image/png`.

```powershell
curl.exe -X POST "http://127.0.0.1:8000/predict/overlay" `
  -F "file=@C:\path\to\car.jpg" `
  --output damage-overlay.png
```

### `POST /predict/mask`

Returns a grayscale, class-index PNG mask:

- `0` — background
- `1` — dent
- `2` — scratch
- `3` — crack
- `4` — glass shatter
- `5` — lamp broken
- `6` — tire flat

```powershell
curl.exe -X POST "http://127.0.0.1:8000/predict/mask" `
  -F "file=@C:\path\to\car.jpg" `
  --output damage-mask.png
```

---

## 🔧 Configuration

Runtime settings are read from `config.json`.

```json
{
  "classes": [
    "dent",
    "scratch",
    "crack",
    "glass shatter",
    "lamp broken",
    "tire flat"
  ],
  "img_size": 512,
  "encoder": "resnet34",
  "test_miou": 0.4592970854211251,
  "test_map": 0.2643195262837977
}
```

Core inference constants are defined in `app.py`:

| Constant | Default | Purpose |
|---|---:|---|
| `MAX_SIDE` | `1024` | Maximum image processing dimension |
| `MIN_AREA_FRAC` | `0.0005` | Minimum region area (`0.05%` of pixels) |
| `S` | `512` | Segmentation model input size |

---

## 🖥️ Web usage

1. Open `http://127.0.0.1:8000`.
2. Upload a clear, well-lit vehicle image.
3. Select **Analyze damage**.
4. Review the damaged-area percentage and overlay.
5. Inspect individual findings, confidence values, and affected image areas.

Supported browser uploads are JPG, PNG, and WEBP with a maximum size of `10 MB`.

---

## 🧪 Operational notes

- 🔐 `/predict` accepts any uploaded image; no authentication is enabled by default.
- 📈 The server reports the first available provider from CUDA and CPU providers.
- 🧹 Regions smaller than `30` pixels or `0.05%` of the image area are discarded.
- 🖼️ Large images are resized before inference to reduce memory use and latency.
- 💾 Use the `/predict/mask` endpoint when downstream software needs per-pixel class indices.
- 🧱 For production deployment, add authentication, upload limits, request logging, CORS policy, TLS, and a reverse proxy.
- 📦 Keep model artifacts and application dependencies pinned for reproducible deployment.

---

## 📄 License

No license is currently specified in this repository. A project license should be added before redistribution or commercial use.

---

## 🤝 Contributing

Contributions are welcome. Before submitting:

1. Test changes locally with representative vehicle images.
2. Preserve the existing API response shape when possible.
3. Document API or configuration changes.
4. Do not commit virtual environments or private model data.

