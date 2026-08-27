# Aperture — AI-Powered Image Quality & Defect Detection

A full-stack application that accepts an image, analyzes it with a hybrid
classical-feature + learned-model pipeline, and returns a structured quality
assessment (score, label, detected issues, explanations), persisted to a
database with a browsable history.

No external AI/vision APIs are used anywhere in this project — all analysis
runs locally using OpenCV, scikit-image, and scikit-learn.

## Architecture

```
┌─────────────┐      HTTP       ┌──────────────────┐     loads at startup    ┌───────────────────┐
│   Frontend   │ ───────────▶   │   FastAPI backend │ ───────────────────▶   │  ML artifacts       │
│ (HTML/CSS/JS)│  /api/*, /health│  (backend/main.py)│                        │  (RandomForest x6)  │
│  served by   │ ◀───────────   │                    │                        │  ml/model_artifacts │
│    nginx     │      JSON       │  SQLite persistence│                        └───────────────────┘
└─────────────┘                 └──────────────────┘
```

- **`ml/`** — feature extraction (`features.py`), synthetic data generation +
  training (`train.py`), inference (`inference.py`). This is a standalone,
  independently runnable module — see [Model training](#model-training--how-inference-works).
- **`backend/`** — FastAPI REST API (`main.py`), SQLAlchemy models
  (`database.py`), Pydantic schemas (`schemas.py`). Imports the `ml` module
  directly for inference (no network hop between "backend" and "ML service"
  — they run in the same process for simplicity and latency, though the code
  is factored so they could be split into separate services later).
- **`frontend/`** — plain HTML/CSS/JS single-page app, no build step.
- **`docker-compose.yml`** — orchestrates backend + frontend (nginx) containers.

## AI / ML approach

**Hybrid classical-feature + learned-model approach.** Twelve interpretable
image statistics are extracted per image (Laplacian-variance sharpness,
brightness/exposure clipping, contrast, Immerkaer noise estimation, gradient
texture energy, HSV saturation stats, JPEG-blockiness and dead-region
indicators for corruption). These features feed five Random Forest binary
classifiers (one per defect type) and one Random Forest regressor (overall
quality score).

This was chosen over training a deep network from scratch because: (1) no
external pretrained weights or AI services are permitted, so a CNN would
need to learn useful visual representations from a small dataset within a
tight time budget — high risk of underfitting or poor generalization; (2)
the required defect categories each have well-understood, physically
motivated classical descriptors, so a small learned model on top of them is
far more data-efficient; (3) Random Forests provide feature-importance
output for free, directly satisfying the explainability requirement.
Full reasoning, metrics, and limitations are in **[EVALUATION.md](./EVALUATION.md)**.

## Model training — how inference works

The model is trained **at Docker build time** (see `backend/Dockerfile`),
using synthetically generated training data — no external dataset download
is required, so the whole pipeline is reproducible from source alone.
Training takes well under a minute (classical features + small forests, not
deep-net training).

At runtime, `backend/main.py` imports `ml/inference.py`, which lazily loads
the trained `.joblib` artifacts on first request and keeps them in memory
for the life of the process (`ml/inference.py::_load`). Each `/api/analyze`
call: decodes the uploaded image → extracts the 12 features
(`ml/features.py::extract_features`) → runs all six models → assembles the
structured JSON response → persists it to the database.

To retrain manually:
```bash
cd ml
pip install -r ../backend/requirements.txt
python train.py
```
This regenerates `ml/model_artifacts/*.joblib` and `eval_results.json`.

## API

| Method | Path | Description |
|---|---|---|
| GET | `/health` | Health/status check — reports whether the model is loaded |
| POST | `/api/analyze` | Upload an image (`multipart/form-data`, field `file`) → returns analysis, persists it |
| GET | `/api/results?limit=&offset=` | List previous analyses (summary view) |
| GET | `/api/results/{id}` | Full detail for one previous analysis |
| DELETE | `/api/results/{id}` | Delete a previous analysis |

### Example request

```bash
curl -X POST http://localhost:8000/api/analyze \
  -F "file=@sample_images/blur_medium.jpg;type=image/jpeg"
```

### Example response

```json
{
  "id": 1,
  "filename": "blur_medium.jpg",
  "created_at": "2026-08-27T11:35:50.580545",
  "quality_score": 60,
  "quality_label": "DEGRADED",
  "issues": [
    {
      "type": "blur",
      "severity": "high",
      "confidence": 0.964,
      "explanation": "Laplacian sharpness variance is 19.1 (lower means blurrier); low edge/texture energy (41.4) supports this."
    }
  ],
  "image_stats": {
    "width": 512, "height": 512, "sharpness": 19.09,
    "mean_brightness": 115.4, "contrast": 72.21,
    "noise_sigma": 0.3, "saturation_mean": 89.16
  },
  "explainability": {
    "method": "Random Forest feature importances + rule-grounded statistic explanations",
    "top_contributing_factors": [
      {"feature": "blockiness_ratio", "importance": 0.414},
      {"feature": "texture_energy", "importance": 0.109}
    ]
  }
}
```

### Error handling

- `400` — unreadable/corrupt/empty image
- `413` — file exceeds 15MB limit
- `415` — unsupported content type
- `404` — analysis ID not found
- `500` — unexpected server error (logged, not leaked to client in detail)

## Quality score & label

- `quality_score` (0–100) comes from a regressor trained on the same
  features, calibrated against synthetic-degradation severity during
  training.
- `quality_label`: `ACCEPTABLE` (score ≥ 75, no high-severity issue),
  `DEGRADED` (score ≥ 40), otherwise `DEFECTIVE`.

## Database

SQLite by default (zero-config, file-based, works out of the box in
Docker). Swap to Postgres by setting the `DATABASE_URL` environment
variable, e.g.:
```
DATABASE_URL=postgresql://user:password@host:5432/imagequality
```
(Add `psycopg2-binary` to `backend/requirements.txt` if using Postgres.)
The schema (`backend/database.py::AnalysisResult`) is created automatically
on startup via SQLAlchemy — no manual migration step needed for this
assessment's scope.

## Running locally without Docker

```bash
# 1. Train the model (one-time)
cd ml
pip install -r ../backend/requirements.txt
python train.py

# 2. Run the backend
cd ../backend
DATABASE_URL="sqlite:////$(pwd)/../data/analysis.db" \
  uvicorn main:app --host 0.0.0.0 --port 8000

# 3. Serve the frontend (separate terminal)
cd ../frontend
python3 -m http.server 3000
```
When run this way (no nginx proxy), open `frontend/app.js` and set
`window.API_BASE_OVERRIDE = 'http://localhost:8000/api'` and
`window.HEALTH_URL_OVERRIDE = 'http://localhost:8000/health'` before the
`<script src="app.js">` tag in `index.html` (or serve behind any reverse
proxy that maps `/api` and `/health` to port 8000) — Docker Compose (below)
handles this automatically via nginx and needs no changes.

## Running with Docker Compose (recommended)

```bash
docker compose up --build
```
- Frontend: **http://localhost:3001**
- Backend API: **http://localhost:8000** (also reachable via the frontend's
  `/api` proxy at :3001)
- Health check: **http://localhost:8000/health**

The backend trains its model during the image build (reproducible, no
external downloads) and persists analysis history to a named Docker volume
(`db-data`), so history survives container restarts (`docker compose down`
+ `up` again) but not `docker compose down -v`.

Configurable via environment variables in `docker-compose.yml`:
- `DATABASE_URL` — defaults to a SQLite file inside the `db-data` volume.

## Sample images

`sample_images/` contains one demonstration image per issue type
(generated by `ml/train.py` from a real base photograph), plus a clean
image and a compound-degradation example, for quick manual testing:
`clean.jpg`, `blur_medium.jpg`, `underexposure_medium.jpg`,
`overexposure_medium.jpg`, `noise_medium.jpg`, `corruption_medium.jpg`,
`compound_blur_noise.jpg`.

## Evaluation

See **[EVALUATION.md](./EVALUATION.md)** for full metrics (accuracy,
precision, recall, F1, ROC-AUC, confusion matrices per issue type),
feature importances, and an honest discussion of failure cases and
limitations.

## Project structure

```
.
├── backend/
│   ├── main.py            # FastAPI app, all endpoints
│   ├── database.py        # SQLAlchemy models + session
│   ├── schemas.py         # Pydantic response models
│   ├── requirements.txt
│   └── Dockerfile
├── ml/
│   ├── features.py        # feature engineering
│   ├── train.py           # synthetic data generation + training + eval
│   ├── inference.py        # loads model, runs prediction pipeline
│   └── model_artifacts/    # trained .joblib files + eval_results.json (generated)
├── frontend/
│   ├── index.html
│   ├── style.css
│   ├── app.js
│   ├── Dockerfile
│   └── nginx.conf
├── sample_images/          # generated demonstration images
├── docker-compose.yml
├── EVALUATION.md
└── README.md
```

## Bonus items implemented

- Analysis history with delete
- Confidence + severity per issue (a light form of uncertainty reporting)
- Health/status endpoint (`/health`)
- Explainability via feature importances + grounded statistic explanations

## Not implemented (out of scope for the time budget)

- Batch analysis, quality heatmaps/localization, automated test suite,
  CI/CD, model versioning. These would be natural next additions — see
  the "Optional / Bonus Work" list in the assessment brief.
