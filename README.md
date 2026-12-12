# Group 165 | Local-only Assignment 1

All execution uses **Windows Command Prompt (CMD)** and localhost. No cloud login, API key, password, or `.cmd` launcher is needed. Use **Python 3.11 (64-bit)**.

## 1. Set up once (CMD, inside extracted group165_hotel_ml folder)
```cmd
py -3.11 --version
py -3.11 -m venv .venv
.venv\Scripts\python.exe -m pip install --upgrade pip
.venv\Scripts\python.exe -m pip install -r requirements.txt
.venv\Scripts\python.exe -m pip check
.venv\Scripts\python.exe -m pytest -q
```
If Python 3.11 is missing, install it first; do not reuse an Anaconda environment. No activation required.

## 2. Run pipeline once (CMD window 1)
```cmd
.venv\Scripts\python.exe -m src.pipeline
```
Check `outputs/metrics.json`, `outputs/hotel_cancellation_model.joblib`, and the EDA charts.

## 3. Start persistent local Prefect server (CMD window 2, keep open)
```cmd
set PREFECT_API_URL=http://127.0.0.1:4200/api
set PREFECT_API_KEY=
.venv\Scripts\prefect.exe server start
```
Dashboard: http://127.0.0.1:4200

## 4. Start 2-minute scheduled deployment (CMD window 3, keep open)
```cmd
set PREFECT_API_URL=http://127.0.0.1:4200/api
set PREFECT_API_KEY=
.venv\Scripts\python.exe -m src.serve
```
This creates a local Prefect deployment with 120-second interval. Check the dashboard for runs, logs, deployment and schedule. The PC and both CMD windows must remain running. **Do not use `prefect cloud login` or `python -m prefect`.**

## 5. Start FastAPI (CMD window 4, keep open)
```cmd
.venv\Scripts\python.exe -m uvicorn src.api:app --host 127.0.0.1 --port 8000
```
Swagger UI: http://127.0.0.1:8000/docs
Test GET `/health`, `/model/metrics`, `/prefect/flows`, `/prefect/deployments`, `/prefect/runs`, `/prefect/counts`. Prefect APIs call the built-in local Prefect REST API on port 4200. A 503 means the Prefect server is unreachable; 404 at `/` is normal. Capture screenshots of responses (HTTP 200) and Prefect dashboard schedule and logs.

## Requirement coverage
1.1 business problem: `165.docx`; 1.2 ingestion: `src/pipeline.py`; 1.3 preprocessing: numeric median imputation, scaling, missing values, statistics; 1.4 EDA: charts, correlations, binning, encoding and feature importance; 1.5 DataOps: `src/flow.py`, `src/serve.py`, local Prefect dashboard, logs and 120-second schedule; 3.1-3.3: Prefect built-in REST API exposed through FastAPI, Swagger testing and screenshots.

## Submission caveat
The original assignment specifically asks for a **Cloud dashboard**. This local-only version follows your revised requirement but **does not meet that literal cloud-hosting condition**. Ask the instructor whether local Prefect dashboard evidence is acceptable. Add real screenshots, member contributions and recorded video link to `165.docx` before submitting.
