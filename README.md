# CarCheck AI

**Vehicle damage detection through semantic segmentation**

CarCheck AI is an end-to-end computer vision application that analyzes vehicle photographs and identifies six categories of visible damage: dents, scratches, cracks, shattered glass, broken lamps, and flat tires. The project combines a U-Net segmentation model, ONNX Runtime inference, OpenCV image processing, FastAPI services, and a responsive browser interface.

## Table of Contents

- [Overview](#overview)
- [Key Capabilities](#key-capabilities)
- [System Architecture](#system-architecture)
- [Inference Pipeline](#inference-pipeline)
- [Model Information](#model-information)
- [Technology Stack](#technology-stack)
- [Repository Structure](#repository-structure)
- [Requirements](#requirements)
- [Installation](#installation)
- [Running the Application](#running-the-application)
- [Web Interface](#web-interface)
- [REST API](#rest-api)
- [Response Reference](#response-reference)
- [Configuration](#configuration)
- [Performance and Processing Limits](#performance-and-processing-limits)
- [Security and Deployment Considerations](#security-and-deployment-considerations)
- [Testing and Validation](#testing-and-validation)
- [Known Limitations](#known-limitations)
- [Roadmap](#roadmap)
- [Contributing](#contributing)
- [License](#license)

## Overview

CarCheck AI accepts a vehicle image through a browser or HTTP request, performs semantic segmentation at a fixed model resolution, restores the resulting mask to the original image dimensions, and separates each detected damage class into connected regions.

For every significant region, the system provides:

- Damage category
- Average confidence score
- Pixel area percentage
- Bounding-box coordinates
- An image-wide damaged-area percentage
- A color-coded overlay or raw class-index mask

The application is intended for technical evaluation, research, prototyping, and integration demonstrations. It is not a certified vehicle inspection or insurance assessment system.

## Key Capabilities

- Browser-based image upload using drag-and-drop or file selection
- JPEG, PNG, and WEBP input support
- Semantic segmentation for six damage categories
- Automatic CUDA-to-CPU provider selection
- JSON findings with region-level confidence
- Total damaged-area and per-category area calculations
- Overlay generation with a semi-transparent damage mask
- Raw grayscale masks containing pixel-level class indices
- Automatic filtering of small, likely noisy regions
- Interactive OpenAPI documentation through Swagger UI
- Health monitoring endpoint

## System Architecture

```mermaid
flowchart LR
    C[Web Browser / REST Client] -->|Upload image| API[FastAPI Application]
    API --> Decode[Image Decoding and Validation]
    Decode --> Resize[Resize and RGB Conversion]
    Resize --> Normalize[Normalize and Convert to NCHW]
    Normalize --> Runtime[ONNX Runtime]

    subgraph Inference[Semantic Segmentation]
        Runtime --> UNet[U-Net]
        UNet --> Encoder[ResNet34 Encoder]
        Encoder --> Probability[Class Probability Tensor]
    end

    Probability --> Restore[Restore to Original Resolution]
    Restore --> Mask[Argmax Class-Index Mask]
    Mask --> Components[Connected-Component Analysis]
    Components --> Filter[Minimum-Area Filtering]
    Filter --> Findings[Structured Findings]
    Filter --> Overlay[Overlay or Raw Mask]

    Findings --> API
    Overlay --> API
    API --> Response[JSON or PNG Response]
    Response --> C
```

### Architectural components

| Component | Responsibility |
|---|---|
| Browser interface | Image selection, preview, request submission, and results presentation |
| FastAPI | HTTP routing, multipart file handling, API documentation, and response generation |
| OpenCV | Image decoding, resizing, conversion, mask encoding, and connected-component analysis |
| NumPy | Tensor manipulation and numerical processing |
| ONNX Runtime | Portable execution of the trained segmentation model |
| U-Net | Pixel-level class prediction |
| ResNet34 encoder | Feature extraction through transfer learning |

## Inference Pipeline

1. The uploaded byte stream is decoded as an OpenCV image.
2. Images are converted from BGR to RGB.
3. If the longest side exceeds 1024 pixels, the image is proportionally downscaled.
4. The image is resized to `512 × 512` for model inference.
5. Pixel values are normalized from the `[0, 255]` range to `[0, 1]`.
6. Channel order is converted to NCHW format:

```text
HWC to BCHW
(height, width, channels) -> (batch, channels, height, width)
```

7. ONNX Runtime executes the U-Net model.
8. The probability tensor has one map per damage class.
9. The argmax operation produces a class-index mask.
10. The mask is resized to the original processed image dimensions.
11. OpenCV identifies connected regions for each damage class.
12. Regions below the configured area threshold are discarded.
13. The remaining regions are converted into JSON findings and optional PNG outputs.

### Per-region metrics

For each detected component:

- **Type:** Predicted damage class
- **Confidence:** Mean probability for the predicted class across component pixels
- **Area percentage:** Component pixel count divided by total image pixels
- **Bounding box:** Top-left coordinates and component width and height

The total damaged area is calculated as the percentage of pixels assigned to any non-background class.

## Model Information

| Property | Value |
|---|---|
| Segmentation architecture | U-Net |
| Encoder | ResNet34 |
| Training strategy | Transfer learning |
| Training dataset | CarDD |
| ONNX input shape | `(1, 3, 512, 512)` |
| ONNX output shape | `(1, 7, 512, 512)` |
| Maximum processing dimension | 1024 pixels |
| Test mean intersection-over-union | 0.459297 |
| Test mean average precision | 0.264320 |

The seven output channels represent background plus six damage classes.

### Damage classes

| Index | Class | Application label |
|---:|---|---|
| 0 | Background | Not damage |
| 1 | Dent | Red |
| 2 | Scratch | Green |
| 3 | Crack | Yellow |
| 4 | Glass shatter | Blue |
| 5 | Lamp broken | Orange |
| 6 | Tire flat | Purple |

Model behavior can vary significantly based on image quality, camera angle, lighting, occlusion, vehicle type, and the distance between the camera and the damage.

## Technology Stack

| Layer | Technology |
|---|---|
| Programming language | Python |
| Web framework | FastAPI |
| ASGI server | Uvicorn |
| Machine learning runtime | ONNX Runtime |
| Deep learning model | U-Net with ResNet34 encoder |
| Image processing | OpenCV |
| Numerical operations | NumPy |
| Frontend | HTML, CSS, JavaScript |
| API documentation | OpenAPI with Swagger UI and ReDoc |
| Environment management | Python virtual environment or uv |

## Repository Structure

```text
Ai-Project/
├── app.py                       # FastAPI application and inference implementation
├── config.json                  # Class names, model input size, and model metrics
├── pyproject.toml               # Python project metadata
├── car_damage_unet.onnx         # ONNX segmentation model
├── car_damage_unet_weights.pth  # PyTorch model weights
├── README.md                    # Technical documentation
├── static/
│   ├── index.html               # Browser interface
│   ├── app.js                   # Client-side upload and result handling
│   ├── styles.css               # Interface styling
│   └── commnad.md               # Local server command
└── src/
    └── ai_project/
        └── __init__.py          # Package entry point
```

Model and runtime files should be excluded from source-control changes unless the repository is intentionally managing binary model artifacts.

## Requirements

- Windows, Linux, or macOS
- Python 3.14 or newer
- `car_damage_unet.onnx` in the project root
- At least 2 GB of available memory recommended
- Optional NVIDIA GPU and compatible ONNX Runtime package

## Installation

### 1. Clone the repository

```powershell
git clone <repository-url>
cd Ai-Project
```

### 2. Create a virtual environment

```powershell
python -m venv .venv
```

### 3. Activate the environment on Windows

```powershell
.\.venv\Scripts\Activate.ps1
```

If script execution is disabled for the current PowerShell session:

```powershell
Set-ExecutionPolicy -Scope Process -ExecutionPolicy Bypass
.\.venv\Scripts\Activate.ps1
```

### 4. Install dependencies

```powershell
python -m pip install --upgrade pip
python -m pip install fastapi uvicorn[standard] python-multipart
python -m pip install numpy opencv-python-headless onnxruntime
```

For GPU inference, install a compatible GPU build of ONNX Runtime:

```powershell
python -m pip uninstall onnxruntime
python -m pip install onnxruntime-gpu
```

GPU package selection must match the installed NVIDIA driver, CUDA runtime, and operating system.

### 5. Verify model assets

Confirm that the following file exists:

```text
car_damage_unet.onnx
```

## Running the Application

Start the development server:

```powershell
python -m uvicorn app:app --reload
```

By default, Uvicorn exposes the application at:

- Web interface: `http://127.0.0.1:8000`
- Swagger UI: `http://127.0.0.1:8000/docs`
- ReDoc: `http://127.0.0.1:8000/redoc`
- Health endpoint: `http://127.0.0.1:8000/health`

To listen on all interfaces:

```powershell
python -m uvicorn app:app --host 0.0.0.0 --port 8000
```

Use `--host 0.0.0.0` only in environments where network exposure is intended and has been secured.

## Web Interface

The browser interface provides:

1. Drag-and-drop or file-browser image selection
2. A preview of the selected photograph
3. Damage-analysis submission
4. A loading state during inference
5. Summary status and damaged-area percentage
6. The original image with the predicted mask overlaid
7. Individual findings with area and confidence values

Browser-side upload restrictions:

| Restriction | Value |
|---|---|
| Supported formats | JPEG, PNG, WEBP |
| Maximum file size | 10 MB |

Server-side validation should also be enforced for production deployments because browser restrictions can be bypassed.

## REST API

### Health check

```http
GET /health
```

Example response:

```json
{
  "status": "ok",
  "provider": "CPUExecutionProvider"
}
```

The provider field is the first execution provider available from the configured CUDA and CPU provider list.

### Web interface

```http
GET /
```

Returns the application HTML document.

### Structured prediction

```http
POST /predict
Content-Type: multipart/form-data
```

Parameters:

| Name | Type | Required | Description |
|---|---|---:|---|
| `file` | File | Yes | Vehicle image |
| `return_mask` | Boolean | No | Adds a base64-encoded overlay PNG |

PowerShell example:

```powershell
curl.exe -X POST "http://127.0.0.1:8000/predict?return_mask=true" `
  -F "file=@C:\images\vehicle.jpg"
```

Python example:

```python
import requests

with open("vehicle.jpg", "rb") as image:
    response = requests.post(
        "http://127.0.0.1:8000/predict",
        params={"return_mask": True},
        files={"file": image},
        timeout=60,
    )

response.raise_for_status()
print(response.json())
```

### Overlay prediction

```http
POST /predict/overlay
Content-Type: multipart/form-data
```

Returns a semi-transparent damage overlay as `image/png`.

```powershell
curl.exe -X POST "http://127.0.0.1:8000/predict/overlay" `
  -F "file=@C:\images\vehicle.jpg" `
  --output damage-overlay.png
```

### Raw mask prediction

```http
POST /predict/mask
Content-Type: multipart/form-data
```

Returns a one-channel PNG where each pixel contains a class index.

| Pixel value | Meaning |
|---:|---|
| 0 | Background |
| 1 | Dent |
| 2 | Scratch |
| 3 | Crack |
| 4 | Glass shatter |
| 5 | Lamp broken |
| 6 | Tire flat |

```powershell
curl.exe -X POST "http://127.0.0.1:8000/predict/mask" `
  -F "file=@C:\images\vehicle.jpg" `
  --output damage-mask.png
```

## Response Reference

Example `/predict` response:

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
    "scratch": 2.810,
    "dent": 1.451
  },
  "damages": [
    {
      "type": "scratch",
      "confidence": 0.8321,
      "area_percent": 2.810,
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

### Field definitions

| Field | Type | Description |
|---|---|---|
| `image.width` | Integer | Processed image width |
| `image.height` | Integer | Processed image height |
| `damage_detected` | Boolean | Whether at least one qualifying region was found |
| `num_damages` | Integer | Number of qualifying connected regions |
| `total_damaged_area_percent` | Number | Percentage of image covered by all damage classes |
| `area_percent_by_type` | Object | Combined area percentage for each detected class |
| `damages` | Array | Individual detected regions |
| `damages[].type` | String | Predicted damage category |
| `damages[].confidence` | Number | Mean class probability for the region |
| `damages[].area_percent` | Number | Region area as a percentage of the image |
| `damages[].bbox` | Object | Region bounding box in pixels |
| `overlay_png_base64` | String | Base64 PNG, present only when requested |

## Configuration

Runtime class and model metadata are defined in `config.json`:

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

Core constants in `app.py`:

| Constant | Default | Purpose |
|---|---:|---|
| `MAX_SIDE` | 1024 | Maximum processed image side |
| `MIN_AREA_FRAC` | 0.0005 | Region threshold of 0.05 percent |
| `S` | 512 | Model input dimension |

Changes to class names or class count must remain synchronized with the model output, configuration file, frontend legend, and application documentation.

## Performance and Processing Limits

- The application downsizes images whose longest side exceeds 1024 pixels.
- Regions smaller than 30 pixels are discarded.
- Regions smaller than 0.05 percent of the total image area are discarded.
- The same image is resized to `512 × 512` for inference regardless of its original aspect ratio.
- ONNX Runtime attempts CUDA execution first when available.
- CPU execution is used as the fallback.
- Inference is CPU-bound unless a compatible GPU provider is installed.
- The current implementation loads the ONNX model once at process startup.

For high-throughput deployments, consider:

- Request queuing
- Multiple worker processes
- A GPU-optimized ONNX Runtime build
- Async task execution
- Result caching
- Object storage for uploaded media
- Independent inference and web tiers
- Container resource and timeout limits

## Security and Deployment Considerations

The default configuration is suitable for local development, not public production use. A production deployment should include:

- Authentication and authorization
- Strict file-size and MIME-type validation
- Image decoding limits
- Request rate limiting
- CORS restrictions
- HTTPS or TLS termination
- Trusted reverse proxy configuration
- Temporary file cleanup
- Request and inference logging
- Secrets management
- Dependency vulnerability scanning
- Container health checks
- Resource limits
- Virus and malware scanning if uploads are untrusted
- Data retention and privacy controls

The application does not currently authenticate users, persist uploads, or store inference history.

## Testing and Validation

Before deployment, validate:

1. Startup without missing model or configuration files
2. `/health` availability and provider reporting
3. Valid JPEG, PNG, and WEBP uploads
4. Invalid or corrupt file handling
5. Images larger and smaller than the 1024-pixel limit
6. CPU and GPU inference paths
7. Overlay output encoding
8. Raw mask encoding
9. Region filtering behavior
10. API response consistency

Recommended automated test coverage includes unit tests for decoding, preprocessing, region extraction, and response construction, plus integration tests for every HTTP endpoint.

## Known Limitations

- The reported metrics describe the training/evaluation result and do not guarantee real-world accuracy.
- Bounding boxes represent connected damage regions, not manually inspected or legally certified findings.
- Small or visually subtle damage may be excluded by minimum-area filtering.
- Confidence values are model probabilities, not calibrated estimates of assessment correctness.
- Severe glare, reflections, poor lighting, motion blur, and extreme viewpoints can reduce accuracy.
- Images containing multiple vehicles or complex scenes may produce false-positive regions.
- The API does not verify whether an uploaded image contains a vehicle.
- The application has no authentication or persistent audit trail.
- The package metadata does not currently list runtime dependencies in `pyproject.toml`.

## Roadmap

Potential improvements include:

- Add explicit dependency declarations and lock files
- Add automated unit and integration tests
- Calibrate confidence scores
- Add batch inference
- Add request authentication
- Add Docker and Compose support
- Add CI/CD pipelines
- Add model-version reporting
- Add severity estimation
- Add repair-cost estimation only after calibration and validation
- Add monitoring, tracing, and metrics
- Add support for deployment on object storage or a GPU inference service

## Contributing

Contributions should preserve API compatibility and include relevant test coverage.

Before submitting a change:

1. Run the application locally with representative images.
2. Test the complete upload and inference workflow.
3. Verify `/health`, `/predict`, `/predict/overlay`, and `/predict/mask`.
4. Document configuration or response-schema changes.
5. Avoid committing virtual environments, credentials, private datasets, or generated outputs.
6. Do not include large model artifacts unless binary distribution is intentional.

## License

No license is currently specified in this repository. A license must be added before the project can be considered available for unrestricted reuse or commercial distribution.
