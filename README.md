# MYOVISION AI — Retinal Image Classification Research Demonstration

MYOVISION AI is a local React and FastAPI demonstration for the completed exploratory EfficientNetB0 image-classification experiment. It reuses the saved validation-selected fine-tuned checkpoint and the repository's existing inference preprocessing. It does not train a model.

The model predicts the dataset's `Myopia_images` or `Normal_images` folder convention. These are **provisional, unverified folder-derived labels**, not established clinical diagnoses. Results are not clinical validation, are not medical advice, and must not be used to make health decisions. Patient-level independence is unknown because patient identifiers are unavailable.

## Project contents

| Area | Purpose |
|---|---|
| `frontend/` | Responsive React/Vite web experience, Tailwind styling, routing, motion, charts, and upload validation |
| `backend/` | FastAPI endpoints for readiness, experiment information, and in-memory image inference |
| `src/models/` | Existing EfficientNetB0 architecture |
| `src/demo/predictor.py` | Shared saved-checkpoint loading, evaluation transforms, and image prediction |
| `configs/` | JSON model and training configuration |
| `artifacts/runs/experiment-20261024T105610.748882Z/` | Completed split records, validation-selected model checkpoint, held-out metrics and predictions |
| `reports/` and `docs/` | Dataset audit, provenance, duplicate analysis, and experiment limitations |

## Technology stack

- **Frontend:** React 19, Vite 8, Tailwind CSS 3, Framer Motion, React Router, Axios, Lucide React, and Recharts.
- **Backend:** FastAPI, Uvicorn, Pillow, and the existing Python/PyTorch/torchvision inference stack.
- **Runtime:** Python 3.15 virtual environment and Node.js 24 in the verified local setup.

## Architecture

```mermaid
flowchart LR
  A[React browser] -->|JPG / PNG bytes, local API| B[FastAPI]
  B --> C[Shared Python evaluation preprocessing]
  C --> D[Saved EfficientNetB0 checkpoint]
  D --> B
  B -->|class, score, timestamp| A
  E[Saved test metrics JSON] --> B
```

The API loads the saved checkpoint once when it starts. Uploaded image bytes are read in bounded memory, decoded and discarded after the request; the app does not save images. CORS allows only the configured frontend origin. The result page can be printed or saved as a PDF through the browser.

## Experiment reference

- Architecture: ImageNet `IMAGENET1K_V1` EfficientNetB0, 128-unit ReLU classification layer, dropout 0.5 and 0.3, sigmoid output.
- Input: RGB image resized to 224×224, tensor conversion, ImageNet normalization (`[0.485, 0.456, 0.406]` mean and `[0.229, 0.224, 0.225]` standard deviation). This is the exact deterministic validation/test transform configured for the saved experiment.
- Training: frozen-backbone stage (Adam, learning rate 0.001, up to 20 epochs), then fine-tuning of the configured final feature blocks (learning rate 0.00001, up to 10 epochs); validation loss selected the checkpoint.
- Selected checkpoint: `artifacts/runs/experiment-20261024T105610.748882Z/checkpoints/run-20261024T105716.166601Z/efficientnet_b0_best_validation.pt`, fine-tuning stage, epoch 6.
- Class mapping: Myopia = 0; Normal = 1. The mapping is taken from the saved training configuration and checked by the inference helper.
- Saved test confusion matrix: `[[6327, 2], [4, 6146]]`, row/column order Myopia (0), Normal (1).
- Saved held-out metrics: accuracy 99.9519%; precision 99.9675%; recall 99.9350%; F1 99.9512%; ROC-AUC 99.9994%. These describe agreement with the unverified dataset folder conventions in this experiment only.
- Total files in the audited collection: 124,794. Exact duplicate audit: 8,795 groups. The evaluation split grouped exact SHA-256 duplicates, but no patient IDs are available and patient independence is not established.

<!-- Screenshot placeholder: add a reviewed application screenshot at docs/screenshots/myovision-overview.png. -->

## Requirements

- Windows with Node.js 20 or newer (the verified local environment used Node 24.16.0).
- The existing `.venv-pytorch315` with compatible PyTorch, torchvision, Pillow, and the experiment's cached ImageNet weights.
- FastAPI backend dependencies from `backend/requirements.txt`.
- Frontend packages from the npm lockfile.
- The saved model checkpoint listed above. It is ignored by Git; restore it from the completed local experiment run if setting up another checkout. Do not replace it with a newly trained model when demonstrating this experiment.

## Install

From the repository root in Windows CMD:

```cmd
.venv-pytorch315\Scripts\python.exe -m pip install -r backend\requirements.txt
cd frontend
npm ci
cd ..
```

The backend dependencies intentionally use plain Uvicorn rather than the optional `standard` extra. The latter adds PyYAML, which is unnecessary for this JSON-configured application and has caused source-build problems in the Python 3.15 environment.

## Run locally

Start the backend in a first CMD window, from the repository root:

```cmd
cd /d "%USERPROFILE%\Desktop\myopiaa finalll"
set MYOVISION_FRONTEND_ORIGIN=http://localhost:5173
.venv-pytorch315\Scripts\python.exe -m uvicorn backend.main:app --host 127.0.0.1 --port 8000
```

Start the frontend in a second CMD window:

```cmd
cd /d "%USERPROFILE%\Desktop\myopiaa finalll\frontend"
set VITE_API_URL=http://127.0.0.1:8000/api
npm run dev -- --host localhost
```

Open the local application at **http://localhost:5173**. FastAPI's interactive API documentation is at **http://127.0.0.1:8000/docs**. To bind a different frontend origin, set `MYOVISION_FRONTEND_ORIGIN` to that exact local origin before starting the API.

## API

| Method | Endpoint | Description |
|---|---|---|
| `GET` | `/api/health` | Reports model readiness and device type, without filesystem paths |
| `GET` | `/api/model-info` | Returns architecture, training summary, dataset counts, saved metrics, label status, and limitations |
| `POST` | `/api/predict` | Accepts raw JPEG/PNG bytes with matching `Content-Type: image/jpeg` or `image/png`; returns the predicted folder category, class index, model confidence, Normal probability, UTC timestamp, and research disclaimer |

Prediction requests are limited to 10 MB and 25 million pixels. MIME type and decoded format must match. Requests with invalid or unreadable images return a clear client error. The API does not return local file paths, image contents, or user identifiers.

## Frontend features

- Overview dashboard and project navigation.
- Drag-and-drop and file-picker image submission with type, size, and image-dimension checks.
- Preview, image metadata, replace/remove actions, loading state, and friendly API errors.
- Prediction results with model confidence, timestamp, architecture, source image, and print/save-as-PDF action.
- Model insight cards, a saved-metric chart, and a confusion matrix.
- Research methodology, scope, data limitations, and settings for light/dark appearance and session-only summary history.
- Responsive layouts, keyboard-accessible navigation and controls, and reduced dependence on external assets.

## Tests and checks

From the repository root:

```cmd
.venv-pytorch315\Scripts\python.exe -m pytest backend\tests -v -p no:cacheprovider
```

From `frontend/`:

```cmd
npm test
npm run build
```

The API tests load the saved model once, compare an existing sample's endpoint output with the shared Python predictor, and check MIME, size, dimension, error, readiness, model-info, and CORS behavior. Frontend unit tests check image extension/MIME and size validation.

## Research limitations

Folder names and their descriptions do not establish that every image has a clinically verified class. The dataset has no patient identifiers, so exact-hash grouping prevents exact duplicate files from crossing the experiment partitions but cannot establish patient-level separation. Near-duplicates, image-source or acquisition artifacts, label quality, the paper's image-count discrepancy, and external generalization remain limitations. A high score against these folder labels does not demonstrate clinical performance and does not reproduce or independently validate the paper's reported result. Longitudinal progression or intervention analysis would need validated patient linkage, dates, repeated clinical outcomes such as SE/AL, and intervention records.

## Existing audit and pipeline tools

The repository's JSON audit configuration and dataset scripts remain available. The audit reads the existing image collection and writes reports under `reports/`; it does not modify source images. The older Streamlit demonstration script remains in `scripts/demo_app.py` only as a prior local demo; **MYOVISION AI is the React application in `frontend/` with its FastAPI service in `backend/`**.
