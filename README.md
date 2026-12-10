# CogniShield AI

An explainable intrusion-detection research prototype combining a PyTorch classifier, federated-learning experiments, anomaly detection, graph analysis, and a web dashboard.

## Current project status

This repository is a local academic prototype, not a production security product.

| Capability | Current implementation |
|---|---|
| Network-flow classification | PyTorch IDS classifier; CSV uploads are streamed without a fixed application size cap, with full-file aggregates and a bounded prediction/XAI preview |
| Anomaly detection | API Isolation Forest uses benign-only training shards when available and reports its baseline source; otherwise it explicitly falls back to bundled benign reference data or a synthetic demo |
| Explainability | Integrated Gradients attributions for every row in CSV/sample predictions; LIME for single-flow/reference explanations; a separate SHAP analysis script |
| Federated learning | In-process synthetic demo, separate-process local Flower FedAvg, and an isolated Flower SecAgg+ simulation (`federated_secure.runner`) |
| Privacy | The isolated simulation clips and noises client updates and reports client-level local DP accounting; it is not record-level DP or a remote multi-organization deployment |
| Multi-agent runtime | Agent profiles and local client simulations; no production endpoint or user-behavior agent deployment |
| Graph analysis and response planning | Synthetic topology, simulated DQN scenarios, and algorithm demonstrations |
| Telemetry ingestion | Authenticated API ingestion and WebSocket delivery for authorized, precomputed flow records; `live_capture.py` does not sniff packets |
| Persistence | Configured PostgreSQL stores attack events, Redis caches graph responses, and Neo4j stores observed attack edges; unset services use explicit SQLite/memory fallbacks |
| Authentication and transport | One configured shared account with signed, expiring HttpOnly cookies; local Compose uses Caddy internal TLS. No user management, MFA, or production identity integration |
| External evaluation | Streaming binary evaluation on labeled CSV/Parquet without refitting the model or scaler |

The CICIDS2017 preprocessing and local training/evaluation path is reproducible, but its supervised-classifier results remain exploratory: the per-class cap changes prevalence, the standard split is row-based rather than capture-day/host-based, and several rare classes have only a handful of test examples. Many attack classes occur in only one capture file, so a capture-file-held-out supervised test cannot evaluate all 15 labels with training examples for each. A separate benign-only anomaly experiment now holds out complete capture files; its weak results are documented below. Do not treat the reported scores as production evidence or use recommendations from this prototype to automatically block traffic.

A cross-dataset run was completed on the CSE-CIC-IDS2018 `Thursday-01-03-2018_TrafficForML_CICFlowMeter.csv` capture using the saved round-10 checkpoint. It evaluated 328,181 valid rows (235,778 benign and 92,403 labeled `Infilteration`) and skipped 2,944 invalid rows. Binary BENIGN-vs-ATTACK results were 66.8% accuracy, 56.9% balanced accuracy, and 57.1% macro F1; attack recall was only 34.2% (60,799 of 92,403 attack rows were missed). This is one capture and one attack family, not broad independent validation; it demonstrates that this model is not suitable for operational blocking.

## Requirements

- Python 3.12 (the backend Dockerfile uses Python 3.12)
- Node.js 20 and npm
- CICIDS2017 flow files for training; see the verified download instructions below

## Setup on Windows

From the project directory:

```powershell
py -3.12 -m venv .venv
.\.venv\Scripts\Activate.ps1
python -m pip install --upgrade pip
pip install -r requirements.txt
```

Download the flow-feature Parquet files from the public [CIC-IDS2017 dataset mirror](https://huggingface.co/datasets/bvsam/cic-ids-2017). The downloader pins a repository revision and verifies each file's SHA-256 digest. It does not download the much larger PCAP payloads.

```powershell
python scripts\download_cicids2017.py --output-dir C:\ids_project\raw_data
$env:COGNISHIELD_RAW_DATA_DIR = "C:\ids_project\raw_data"
```

The dataset card states the original CICIDS2017 files are publicly available for research and requests citation of the original paper. Do not redistribute the downloaded dataset files; cite Iman Sharafaldin, Arash Habibi Lashkari, and Ali A. Ghorbani, “Toward Generating a New Intrusion Detection Dataset and Intrusion Traffic Characterization,” ICISSP, 2018. If using the original CSV files instead, place them in `raw_data\` or set `COGNISHIELD_RAW_DATA_DIR` to their folder.

Preprocess the CSV or Parquet flow files and create five disjoint, non-IID client shards:

```powershell
$env:COGNISHIELD_DATA_DIR = "C:\ids_project\cicids2017_rebuild\data"
$env:COGNISHIELD_MODEL_DIR = "C:\ids_project\cicids2017_rebuild\models"
$env:COGNISHIELD_RESULT_DIR = "C:\ids_project\cicids2017_rebuild\results"
python preprocess.py --raw-dir $env:COGNISHIELD_RAW_DATA_DIR --output-dir $env:COGNISHIELD_DATA_DIR
```

Preprocessing streams the files in bounded batches and keeps up to 50,000 rows per class by default to limit memory use. It normalizes known CICIDS2017 label encoding variants, fits the scaler on training rows only, and writes client shards, a stratified held-out test partition, feature metadata, and a preprocessing manifest under the configured data directory. Because common classes are capped, the resulting class mix and metrics are not a deployment-prevalence estimate.

Run the local FedAvg training experiment:

```powershell
python federated_train.py
```

The model is saved under `COGNISHIELD_MODEL_DIR\fl_global_model.pth` (default: `models\fl_global_model.pth`); round metrics and a per-class evaluation report over the complete held-out split are written under `COGNISHIELD_RESULT_DIR` (default: `results\`). The held-out split comes from a capped-per-class sample, and rare-class supports are too small for reliable performance claims. This single-process experiment is a reproducible baseline; its parameter noise is a heuristic and must not be reported as a differential-privacy guarantee.

For a real Flower orchestration test, start the coordinator in one terminal:

```powershell
python -m federated.flower_server --data-dir $env:COGNISHIELD_DATA_DIR --model-dir $env:COGNISHIELD_MODEL_DIR --result-dir $env:COGNISHIELD_RESULT_DIR --num-clients 5 --rounds 5
```

In five additional terminals, start one process per client, changing `--client-id` from `0` through `4`:

```powershell
python -m federated.flower_client --client-id 0 --data-dir $env:COGNISHIELD_DATA_DIR --server-address 127.0.0.1:8080
```

This uses Flower FedAvg between separate processes on the same host and writes the API-compatible `fl_global_model.pth` plus `flower_round_metrics.csv`, `flower_evaluation_report.json`, and `flower_run.json`. It is still an unencrypted local research experiment: model updates are visible to the coordinator and no formal DP guarantee is enabled.

The runner is intentionally pinned to Flower 1.46.0 because it uses Flower's compatibility `start_server` / `start_client` API. Upgrade only alongside a migration to Flower's current application API.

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

## Run the application locally on Windows

Start from the repository folder in PowerShell and reactivate the project's virtual environment after opening a new terminal:

```powershell
.\.venv\Scripts\Activate.ps1
```

Use the existing trained artifacts; if yours are elsewhere, update these paths:

```powershell
$env:COGNISHIELD_DATA_DIR = "C:\ids_project\data"
$env:COGNISHIELD_MODEL_DIR = "C:\ids_project\models"
$env:COGNISHIELD_RESULT_DIR = "C:\ids_project\results"
```

Create local credentials once by copying `.env.example` to `.env`. Replace the application username/password and signing secret, and keep `COGNISHIELD_COOKIE_SECURE=false` for local HTTP development. Do not copy the example over an already customized `.env`. The password must be at least 12 characters; the secret should be at least 32 bytes. Generate a secret with:

```powershell
Copy-Item .env.example .env
python -c "import secrets; print(secrets.token_hex(32))"
```

In the first terminal, start the API:

```powershell
# Edit .env and replace every application-secret placeholder before starting.
python -m uvicorn api.rest_api:app --reload --env-file .env --host 127.0.0.1 --port 8000
```

In a second terminal:

```powershell
Set-Location frontend
npm ci
npm run dev
```

Open `http://localhost:5173`, sign in with the configured `.env` credentials, and check `http://127.0.0.1:8000/api/health`. The API refuses protected requests if authentication is not configured. If startup reports a socket access error, check whether the port is already in use before starting another copy:

```powershell
Get-NetTCPConnection -State Listen -LocalPort 8000,5173 -ErrorAction SilentlyContinue
```

Stop only a process you recognize and own (Ctrl+C in its terminal). Vite proxies `/api` and `/ws` to port 8000, so keep the API on that port unless you also update `frontend\vite.config.ts`.

## Authorized flow telemetry

The ingestion bridge accepts an authorized flow CSV using canonical feature names or aliases returned by `/api/telemetry/schema`. It does not capture packets or discover endpoints. Use only a trusted exporter and networks you are authorized to monitor. With the API running, set the same credentials as `.env` (the bridge also reads `.env`) and submit a bounded number of rows:

```powershell
python live_capture.py --csv "C:\path\to\authorized-flow-export.csv" --authorized --api-url http://127.0.0.1:8000 --sensor-id lab-sensor --max-flows 10000
```

For an append-only exporter CSV, add `--follow --max-flows 0`. Non-loopback HTTP is rejected; use HTTPS for a remote endpoint. This is flow-record ingestion, not production endpoint monitoring.

## Federated privacy simulation

The existing `federated_train.py` and `federated.flower_*` paths remain experimental baselines and do not provide secure aggregation or a formal privacy guarantee. To run the separate Flower SecAgg+ simulation, use at least three clients and isolated output folders so it does not overwrite your existing model:

```powershell
python -m federated_secure.runner --clients 3 --rounds 2 --epsilon 1 --delta 1e-5 --data-dir "C:\ids_project\cicids2017_rebuild\data" --model-dir "C:\ids_project\secure_models" --result-dir "C:\ids_project\secure_results"
```

The run writes `fl_global_model.pth`, `flower_secure_privacy_report.json`, and `flower_secure_evaluation_report.json`. Its privacy unit is a participating client and its entire local shard, not an individual record. The privacy report uses basic composition across rounds and makes no sampling-amplification claim. This local Ray simulation does not establish a remote multi-organization deployment, organizational identity controls, or production Flower TLS. Flower/Ray warns that Windows simulation support is experimental; use WSL2/Linux for larger experiments.

The verified 3-client/2-round run completed both secure aggregates with a composed client-level budget of `(epsilon=1, delta=1e-5)`. Its internal 47,919-row holdout result was 20.9% accuracy and 0.023 macro F1; predictions were effectively all BENIGN. The configured Gaussian noise standard deviation was about 19.94 per parameter, so this run demonstrates a severe privacy/utility trade-off and the resulting model must not be used operationally. On Windows, Ray also emitted a native access-violation warning during shutdown despite a zero exit status and complete output artifacts; WSL2/Linux is preferred for reliable repeated runs.

## External evaluation

Download and verify the pinned CICIDS2018 flow capture:

```powershell
python scripts\download_cicids2018_eval.py --output-dir "$HOME\Downloads\CogniShield-External-Validation"
```

The script verifies the expected size and SHA-256, writes a dataset manifest, and does not download PCAP files. The dataset files remain outside the repository. To evaluate without refitting the model, scaler, or threshold:

```powershell
$dataset = Join-Path $HOME "Downloads\CogniShield-External-Validation\Thursday-01-03-2018_TrafficForML_CICFlowMeter.csv"
python evaluate_external.py $dataset --data-dir data --model-dir models --result-dir results\external_eval
```

Replace the example path with the actual dataset location. The current report uses the `Thursday-01-03-2018_TrafficForML_CICFlowMeter.csv` capture from the [CIC-IDS2018 mirror](https://huggingface.co/datasets/c01dsnap/CIC-IDS2018/tree/236baa10495af451de38485123a90f60e7632bbd), pinned to revision `236baa10495af451de38485123a90f60e7632bbd`; its SHA-256 is `b0534c5d7d8b41e03df71c6966c995d116a8ed28e61f377c8b14cdf5d28f4edf`. The mirror's README requests citation of the CSE-CIC-IDS2018 dataset; see the [official CIC-IDS2018 page](https://www.unb.ca/cic/datasets/ids-2018.html). The report is written to `external_evaluation.json`; CICIDS2018 labels are collapsed to binary BENIGN-vs-ATTACK and invalid rows are counted. Results are weak, especially attack recall, and are not production evidence.

The web API accepts CSV uploads larger than 10 MiB and streams them in chunks rather than buffering the entire dataset in memory. It analyzes every row with finite numeric values for the required model features, skips invalid rows using the same policy as training preprocessing, and reports the skipped count. It returns prediction details for at most the first 200 valid rows to keep responses and browser rendering bounded. There is no application-level upload byte limit; available disk, memory, server/proxy timeouts, and infrastructure capacity still apply.

## Benign-only anomaly evaluation

The API calibrates Isolation Forest from benign rows in the local client training shards when those shards exist. Its `/api/health` and `/api/overview` responses expose `iforest_baseline_mode`; the fallback modes are `bundled_benign_reference` and `synthetic_demo`, and neither should be mistaken for real benign-only training data. To evaluate the detector independently of the supervised classifier on the held-out local split:

```powershell
python evaluate_zero_day.py --data-dir data --result-dir results\zero_day
```

The report includes attack recall, benign false-positive rate, confusion matrix, and per-attack-class support/recall. The detector is fit only on benign training rows, but the held-out split is row-stratified and attacks may have been used by the supervised classifier. This is not a capture-day-, host-, or temporal-held-out zero-day result, and it does not demonstrate operational detection capability.

For a stricter CICIDS2017 experiment, run the capture-file-held-out evaluator:

```powershell
python evaluate_capture_holdout.py --raw-dir raw_data --result-dir results\capture_holdout
```

It evaluates each capture file in turn, excludes that complete file from baseline sampling and scaler fitting, and trains Isolation Forest only on a bounded benign sample from the other captures. This measures generalization to capture-specific traffic patterns more directly than a random row split; it remains a benchmark experiment on one dataset, not proof of broad zero-day detection. Use `--holdout-file Friday-WorkingHours-Afternoon-DDos.pcap_ISCX.csv.parquet` to run a single fold.

To select an operating threshold without using the test-capture labels, reserve a separate all-benign capture for calibration. On the downloaded dataset, Monday is benign-only:

```powershell
python evaluate_capture_holdout.py --raw-dir raw_data --result-dir results\capture_holdout_calibrated --calibration-file Monday-WorkingHours.pcap_ISCX.csv.parquet --target-fpr 0.05
```

Each tested capture is excluded from fitting and threshold selection; the selected score threshold uses only benign rows from the reserved calibration capture. The 5% target is a research comparison point, not a production recommendation. Calibration performance can differ on other networks, so inspect the held-out false-positive rate and attack recall before drawing conclusions.

The uncalibrated eight-capture run evaluated 2,827,876 rows after skipping 2,867 rows with invalid features. Pooled attack recall was 41.7%, pooled benign false-positive rate was 6.6%, and macro recall across the 14 attack classes with support was 33.1%. Results vary sharply by held-out capture (for example, PortScan recall was 0.1%, while DDoS recall was 63.3%); this run does **not** establish reliable zero-day detection. Its full per-capture metrics are in `results/capture_holdout/capture_holdout_anomaly_evaluation.json`.

The separate Monday-calibrated run evaluated the other seven captures (2,298,395 rows; 2,430 invalid-feature rows skipped). The target 5% false-positive rate was measured on a 5,000-row sample from the reserved benign calibration capture; on held-out captures, pooled false-positive rate was 6.4%, attack recall was 30.8%, and macro recall across 14 supported attack classes was 26.5%. Family-level recall remained highly variable (PortScan 0.07%, Infiltration 80.6% on 36 rows). This stricter calibration experiment still does **not** demonstrate dependable zero-day detection. Full per-capture metrics are in `results/capture_holdout_calibrated/capture_holdout_anomaly_evaluation.json`.

## Optional Compose stack

Compose starts PostgreSQL, Redis, Neo4j, the API, frontend, and a localhost-only Caddy reverse proxy. Copy `.env.example` to `.env`, replace all passwords and application secrets, and point the three `COGNISHIELD_*_HOST_DIR` settings at your actual data/model/results folders. Use forward slashes in Windows paths in `.env`, for example `C:/ids_project/data`.

```powershell
docker compose up --build
```

Open `https://localhost`. Compose enforces Secure cookies and Caddy creates an internal development certificate. If the browser does not trust it, export and add Caddy's local root CA to the current Windows user's trusted roots, then restart the browser:

```powershell
docker compose cp caddy:/data/caddy/pki/authorities/local/root.crt "$env:USERPROFILE\cognishield-caddy-root.crt"
certutil -addstore -user -f Root "$env:USERPROFILE\cognishield-caddy-root.crt"
```

Do not expose this development stack to the Internet or use its internal CA in production. Never commit `.env` or use development credentials in a deployed environment.

## Tests and builds

```powershell
python -m unittest discover -s tests -p "test_*.py" -v
cd frontend
npm run build
```

The GitHub Actions workflow runs the backend test file, builds the frontend, and builds Docker images. It does not publish or deploy them.

## Important limitations before deployment

- Authentication is one shared account, not per-user identity, role-based access, MFA, or enterprise SSO. Production deployment still needs threat modeling, secret management, monitoring, and security review.
- The Compose Caddy certificate is local development TLS, not a publicly trusted deployment certificate. Compose binds services to localhost.
- Kubernetes configuration is not validated on a cluster, and there is no AWS deployment pipeline.
- Telemetry requires an authorized external flow exporter and model-schema features or listed aliases; this project does not capture raw packets.
- Benign-only Isolation Forest experiments on held-out CICIDS2017 captures show weak, highly variable family-level detection. In the Monday-calibrated run, pooled attack recall was 30.8%, macro attack recall was 26.5%, and held-out false-positive rate was 6.4% against a 5% calibration target. These limited single-dataset results are not evidence of reliable zero-day detection or production capability.
- Agent profiles and the Flower simulations do not constitute separately deployed endpoint/user agents or a remote multi-organization federation service.
- The secure aggregation and DP implementation is a local Flower simulation, not a tested remote multi-organization service. Its reported guarantee is client-level local DP under the stated assumptions, not record-level privacy.
- The external evaluation covers one CICIDS2018 capture, and its low attack recall rules out operational blocking with this model.
- Graph analysis, reinforcement learning, Transformer behavior, explainability, and mitigation suggestions remain research demonstrations; do not automatically block traffic based on their output.
- PostgreSQL, Redis, and Neo4j need reachable services and valid credentials; their explicit local fallbacks are for development only.
- `models\fl_xai_explainer.py` is a standalone SHAP analysis script and requires artifacts produced by preprocessing and training.
