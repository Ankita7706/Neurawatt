# NEURAWATT — Edge AI Non-Intrusive Load Monitoring (NILM) Backend

## 1. Project Overview
NEURAWATT is a production-structured residential energy intelligence backend that estimates individual appliance electricity consumption from household aggregate meter readings without requiring dedicated sensors on every appliance. It supports public benchmark ingestion (REDD, UK-DALE), generic CSV/Parquet ingestion, a physics-consistent synthetic NILM data engine, leakage-safe ML dataset preparation, PyTorch 1D-CNN & Autoencoder training, FastAPI endpoints, real-time household simulation, and ONNX FP32/INT8 Edge AI preparation.

## 2. NILM Problem Formulation
Non-Intrusive Load Monitoring (NILM) decomposes aggregate household active power into individual appliance power traces:

$$P_{\text{aggregate}}(t) = \sum_{i=1}^{N} P_{\text{appliance}, i}(t) + \text{noise}(t)$$

NEURAWATT uses a **1D-CNN sequence-to-sequence regression model** (with an optional Denoising Autoencoder frontend) that outputs physical power estimates in Watts—not a simple wattage threshold classifier.

## 3. Backend Architecture
```text
backend/
├── app/
│   ├── main.py                     # FastAPI app, CORS, request size limits, DB init
│   ├── core/                       # Settings (pydantic-settings) & structured logging
│   ├── api/v1/                     # Health, Datasets, Training, Inference, Simulation, Analytics
│   ├── schemas/                    # Pydantic validation & Appliance Taxonomy Registry
│   ├── services/                   # Dataset, Training, Inference, Simulation, Analytics orchestration
│   ├── data/
│   │   ├── adapters/               # REDD, UK-DALE, CSV, Parquet adapters
│   │   ├── preprocessing/          # Cleaning, alignment, resampling, windowing, normalization, augmentation
│   │   ├── synthetic/              # 13 appliance state machines, household/scenario/noise generators, validator
│   │   └── datasets/               # PyTorch NILMDataset, NILMDataModule, multi-format exporter
│   ├── models/                     # NILMCNN1D, NILMDenoisingAutoencoder, AutoencoderEnhancedCNN1D
│   ├── training/                   # Trainer (early stopping, checkpoints), Evaluator, Metrics, Baseline
│   ├── edge/                       # ONNX export, INT8 quantization, FP32 vs INT8 benchmarking
│   ├── database/                   # SQLAlchemy ORM models & SQLite session
│   ├── tasks/                      # ThreadPool background task manager
│   └── utils/                      # Timestamps, reproducibility, path/array validation
├── scripts/run_e2e_pipeline.py     # End-to-end CLI pipeline & benchmark
├── tests/                          # Pytest unit & API integration suite
├── requirements.txt
└── .env.example
```

## 4. Dataset Architecture & Local Directory Structure
```text
data/
├── raw/
│   ├── redd/                       # Place downloaded REDD house_1/, house_2/, ... here
│   └── ukdale/                     # Place downloaded UK-DALE house_1/, house_2/, ... here
├── processed/
├── synthetic/
│   ├── households/
│   └── scenarios/
├── windows/                        # train/, validation/, test/ (.npz, .pt, .parquet, normalizer.json)
├── metadata/                       # SQLite DB & dataset manifests (*_manifest.json)
└── reports/                        # Quality reports & evaluation plots (.png, .json)
```

## 5. REDD Setup
- **Official Source**: http://redd.csail.mit.edu/ (Kolter & Johnson, 2011; license/registration required).
- Download the low-frequency dataset and extract `house_1/`, `house_2/`, etc. (containing `labels.dat` and `channel_*.dat`) into `backend/data/raw/redd/`.
- NEURAWATT never fabricates real benchmark data and raises a clear `FileNotFoundError` if files are absent.

## 6. UK-DALE Setup
- **Official Source**: https://jack-kelly.com/data/ (Kelly & Knottenbelt, 2015).
- Download and extract `house_1/`, `house_2/`, etc. (containing `labels.dat` and `channel_*.dat`) into `backend/data/raw/ukdale/`.

## 7. Data Preprocessing & Leakage-Safe Splitting
- **Cleaning**: UTC timestamp parsing, deduplication, negative active-power flagging, physical outlier clipping, short-gap imputation, MAD noise estimation, and optional Savitzky-Golay smoothing (disabled by default to preserve switching transients).
- **Splitting**: Multi-household datasets split strictly by `household_id`; single-household datasets split chronologically with a gap $\ge \text{window\_length}$ between train/validation/test blocks.
- **Normalization**: `MinMaxScaler` or `Z-score` fitted exclusively on training windows and saved to `normalizer.json` for physical-Watt inverse transformation.

## 8. Synthetic Dataset Generation & Validation
- Supports 13 behavioral appliance state machines (`refrigerator`, `air_conditioner`, `water_heater`, `washing_machine`, `electric_kettle`, `induction_cooktop`, `ceiling_fan`, `led_lighting`, `television`, `microwave`, `iron`, `water_pump`, `laptop_computer`) and 13 scenario presets.
- Automated validator checks non-negativity, aggregate vs. sum consistency, OFF/standby bounds, monotonic timestamps, and state transition order.

## 9. Environment Setup & Running the Backend

### Windows PowerShell
```powershell
cd d:\NILM\backend
python -m venv .venv
.\.venv\Scripts\Activate.ps1
pip install -r requirements.txt
Copy-Item .env.example .env
uvicorn app.main:app --host 127.0.0.1 --port 8000 --reload
```

### Linux / macOS
```bash
cd /path/to/NILM/backend
python3 -m venv .venv
source .venv/bin/activate
pip install -r requirements.txt
cp .env.example .env
uvicorn app.main:app --host 127.0.0.1 --port 8000 --reload
```

## 10. Running Tests
```powershell
# Windows PowerShell
cd d:\NILM\backend
.\.venv\Scripts\python.exe -m pytest tests -v
```
```bash
# Linux / macOS
cd /path/to/NILM/backend
pytest tests -v
```

## 11. Sample End-to-End Dataset, Training, ONNX & Inference Commands
Run the complete pipeline script:
```powershell
cd d:\NILM\backend
.\.venv\Scripts\python.exe -m scripts.run_e2e_pipeline
```

Or via HTTP API (PowerShell `Invoke-RestMethod` / `curl`):
```powershell
# Health check
curl http://127.0.0.1:8000/api/v1/health

# Generate synthetic dataset
curl -X POST http://127.0.0.1:8000/api/v1/datasets/generate-synthetic `
  -H "Content-Type: application/json" `
  -d '{"name":"demo","household_profile":"small","household_count":3,"duration_seconds":14400}'

# Disaggregate aggregate power
curl -X POST http://127.0.0.1:8000/api/v1/inference/disaggregate `
  -H "Content-Type: application/json" `
  -d '{"aggregate_power_watts":[130,135,140,1800,1810,132]}'
```

## 12. API Endpoints Summary
- `GET /api/v1/health` — System readiness, datasets, models
- `GET /api/v1/tasks/{task_id}` — Background task progress
- `GET /api/v1/datasets`, `GET /api/v1/datasets/{id}`, `POST /api/v1/datasets/ingest`, `POST /api/v1/datasets/generate-synthetic`, `POST /api/v1/datasets/validate`, `POST /api/v1/datasets/process`, `GET /api/v1/datasets/{id}/report`
- `POST /api/v1/models/train`, `GET /api/v1/models`, `GET /api/v1/models/{id}`, `GET /api/v1/models/{id}/metrics`, `POST /api/v1/models/{id}/evaluate`
- `POST /api/v1/inference/disaggregate`
- `POST /api/v1/simulation/start`, `POST /api/v1/simulation/stop`, `POST /api/v1/simulation/pause`, `POST /api/v1/simulation/resume`, `GET /api/v1/simulation/status`, `GET /api/v1/simulation/latest`, `GET /api/v1/simulation/history`
- `GET /api/v1/analytics/summary`, `POST /api/v1/analytics/energy`

## 13. Known Limitations & Future Improvements
- **Benchmark Data**: REDD and UK-DALE must be downloaded separately by the user due to licensing/access requirements.
- **Edge Hardware**: ONNX FP32 export and INT8 dynamic quantization are verified on host CPU via ONNX Runtime; ARM/NPU hardware execution has not yet been tested on physical target silicon.
- **Regional Profiles**: Household simulation profiles (`small`, `medium`, `high_consumption`) are configurable simulation templates, not empirical Odisha survey statistics.
- **Future Work**: Static INT8 calibration on representative household windows, PostgreSQL migration via `NEURAWATT_DATABASE_URL`, and ARM Ethos-U / TFLite / ONNX Runtime Mobile deployment benchmarks.
