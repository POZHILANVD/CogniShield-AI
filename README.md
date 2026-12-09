# CogniShield AI

An explainable intrusion-detection research prototype combining a PyTorch classifier, federated-learning experiments, anomaly detection, graph analysis, and a web dashboard.

## Current project status

This repository is a local academic prototype, not a production security product.

| Capability | Current implementation |
|---|---|
| Network-flow classification | PyTorch IDS classifier; the API reports whether a trained model artifact loaded |
| Anomaly detection | Isolation Forest and Transformer demonstrations; the standalone LSTM autoencoder is not part of API inference |
| Explainability | Integrated Gradients-style feature attribution and LIME in the API; a separate SHAP script is available |
| Federated learning | In-process FedAvg demonstrations; `federated_train.py` trains over local client shards |
| Privacy | The current parameter-noise and masking examples do **not** provide formal differential privacy or cryptographic secure aggregation |
| Graph analysis and response planning | Synthetic topology, simulated DQN scenarios, and algorithm demonstrations |
| Live traffic | The WebSocket replays reference/demo rows; packet capture is separate and not connected to the API |

Displayed scores should not be treated as validated benchmark results until the training and evaluation pipeline has been run on the intended dataset. Never use recommendations from this prototype to automatically block production traffic.

## Requirements

- Python 3.12 (the backend Dockerfile uses Python 3.12)
- Node.js 20 and npm
- CICIDS2017 CSV files for training; obtain them from the [Canadian Institute for Cybersecurity dataset page](https://www.unb.ca/cic/datasets/ids-2017.html)

## Setup on Windows

From the project directory:

```powershell
py -3.12 -m venv .venv
.\.venv\Scripts\Activate.ps1
python -m pip install --upgrade pip
pip install -r requirements.txt
```

Put the original CICIDS2017 CSV files in `raw_data\`. If they are stored elsewhere, set `COGNISHIELD_RAW_DATA_DIR` to that directory before running preprocessing.

Preprocess the dataset and create five disjoint, non-IID client shards:

```powershell
python preprocess.py
```

The scaler is fitted on the training partition only. Preprocessing writes client shards, the held-out test partition, feature metadata, and the scaler under `data\`.

Run the local FedAvg training experiment:

```powershell
python federated_train.py
```

The model is saved under `models\fl_global_model.pth`; round metrics are written under `results\fl_log.txt`. This is a single-process experiment over local shards, not a multi-organization Flower deployment. Its parameter noise is a heuristic and must not be reported as a differential-privacy guarantee.

To launch the optional Streamlit research dashboard after preprocessing and training:

```powershell
# Set these only if your artifacts are stored outside the project defaults.
$env:COGNISHIELD_DATA_DIR = "C:\path\to\data"
$env:COGNISHIELD_MODEL_DIR = "C:\path\to\models"
$env:COGNISHIELD_RESULT_DIR = "C:\path\to\results"
streamlit run dashboard\app.py
```

The dashboard uses the same configured artifact directories and reports missing artifacts rather than silently loading files from another machine-specific path. Its replay feed uses saved test flows, not live network capture.

You can override artifact locations with `COGNISHIELD_DATA_DIR`, `COGNISHIELD_MODEL_DIR`, `COGNISHIELD_RESULT_DIR`, and `COGNISHIELD_RAW_DATA_DIR`.

For the optional database services, copy `.env.example` to `.env`, replace the placeholder passwords with unique local values, then start Compose:

```powershell
Copy-Item .env.example .env
docker compose up --build
```

Do not commit `.env` or use development credentials in a deployed environment.

## Run the application

Start the backend from the project directory:

```powershell
python -m uvicorn api.rest_api:app --reload
```

In another terminal:

```powershell
cd frontend
npm ci
npm run dev
```

Open the frontend URL printed by Vite (normally `http://localhost:5173`). The API and interactive docs are at `http://localhost:8000` and `http://localhost:8000/docs`.

Check `GET /api/health` for `model_status` and `reference_data_mode`. If the trained model is unavailable, the application will identify that it initialized an untrained model; predictions from that state are for UI/demo purposes only.

## Tests and builds

```powershell
python -m pytest tests\test_cognishield.py -v
cd frontend
npm run build
```

The GitHub Actions workflow runs the backend test file, builds the frontend, and builds Docker images. It does not publish or deploy them.

## Important limitations before deployment

- Flower is optional and its client adapter is not wired to a running coordinator.
- The API's WebSocket source is a reference-data replay, not live endpoint telemetry.
- PostgreSQL, Redis, and Neo4j are not all used for persistence by the current storage implementation.
- Authentication, authorization, TLS termination, production secret management, formal privacy accounting, and operational response controls still need implementation and review.
- `models\fl_xai_explainer.py` is a standalone SHAP analysis script and requires artifacts produced by preprocessing and training.
