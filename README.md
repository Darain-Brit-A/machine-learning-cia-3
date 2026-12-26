# Heart Risk Monitor

A small end-to-end IoT prototype: a wearable posts vital signs to an API, a model scores the reading, rule-based alerts check the vitals, and a dashboard shows what happened and why.

> **Not a medical device.** The data is synthetic and nothing here has been validated on people. Do not use it for diagnosis, treatment or emergencies.

```
wearable / simulator ──POST /predict──> FastAPI ──> model + alerts ──> SQLite
                                           ▲
                                           └──── Streamlit dashboard
```

## Quickstart

Needs Python 3.12 or newer.

```bash
python -m venv .venv
.venv\Scripts\activate          # Linux/macOS: source .venv/bin/activate
pip install -r requirements.txt
python STARTUP.py               # API on :8000, dashboard on :8501
```

In a second terminal, send simulated readings:

```bash
python scripts/mock_iot_device.py --scenario at-risk    # also: healthy, crisis
python scripts/mock_iot_device.py --scenario at-risk --no-bp   # like a wearable without a cuff
```

Then open <http://localhost:8501>. API docs are at <http://localhost:8000/docs>.

With Docker: `docker compose up --build`. The image trains the models as it builds. Both ports are reachable from this computer only unless you set `HEART_BIND`.

## Layout

| Path | What it holds |
|---|---|
| `heart/` | Shared core: config, data generator, features, training, scoring, alerts, ECG, storage |
| `server/main.py` | HTTP API |
| `dashboard/app.py` | Dashboard: live monitor, history, what-if, model performance |
| `scripts/mock_iot_device.py` | Simulated wearable |
| `scripts/validate_dataset.py` | Data report; fails on duplicates or impossible values |
| `notebooks/` | Dataset exploration |
| `models/` | `model.joblib` (both pipelines) and `metadata.json` (metrics, thresholds, curves) |
| `tests/` | API, core and dashboard tests |

## The data

`python -m heart.data` writes 20,000 readings from 1,000 synthetic patients, one per minute, 49.5% labelled higher-risk. The label is a noisy weighted sum of a hidden per-patient risk, age, blood pressure, SpO₂ and heart rate. Heart rate explained by activity is subtracted first, so exercise alone does not count as risk.

The ECG columns are generated but not used by the models: in this data they carry nothing that heart rate and activity do not.

## The models

There are two, because the target sensors cannot measure blood pressure:

| Model | Used when | Inputs |
|---|---|---|
| Full | the reading has systolic and diastolic pressure (from a cuff) | 13 |
| Wearable only | it does not | 9 |

The inputs are age, sex, heart rate, SpO₂, temperature, activity level and (full model only) blood pressure, plus averages over the last 10 minutes of heart rate, SpO₂, activity and pressure. Training and serving build these with the same code, and a test checks they match.

**How each is chosen** (`python -m heart.train`):

1. 20% of patients are set aside and not used until the end.
2. Logistic regression, random forest, XGBoost and CatBoost are compared with patient-grouped 5-fold cross-validation.
3. The simplest one within one standard error of the best is picked.
4. The decision threshold is set from out-of-fold predictions to reach 90% recall.
5. The result is scored once on the held-out patients.

Logistic regression was picked for both. That is expected: the label is close to a linear formula, so this comparison says nothing about which model would suit real patients. In the saved models, older age, higher heart rate or blood pressure, or lower SpO₂ never lower the score; a test checks this.

### Results on 200 held-out patients (4,005 readings)

| Metric (95% interval, patients resampled) | Full | Wearable only |
|---|:-:|:-:|
| Recall | 0.876 (0.846 – 0.902) | 0.879 (0.848 – 0.908) |
| Precision | 0.926 (0.903 – 0.942) | 0.822 (0.777 – 0.854) |
| F1 | 0.901 (0.878 – 0.919) | 0.849 (0.816 – 0.874) |
| Accuracy | 0.911 (0.897 – 0.925) | 0.857 (0.834 – 0.879) |
| Average precision | 0.971 (0.958 – 0.979) | 0.934 (0.906 – 0.950) |
| ROC AUC | 0.975 (0.967 – 0.981) | 0.941 (0.924 – 0.954) |

| Candidate, cross-validated average precision | Full | Wearable only |
|---|:-:|:-:|
| Logistic Regression | **0.979** | **0.950** |
| Random Forest | 0.960 | 0.905 |
| XGBoost | 0.974 | 0.945 |
| CatBoost | 0.978 | 0.950 |

Baselines on the same patients: **age alone** reaches average precision 0.80 (accuracy 0.74), and a rule (recent systolic ≥ 150 or heart rate ≥ 100) reaches recall 0.57 at precision 0.78.

| If this is not supplied | Full: recall / precision | Wearable: recall / precision |
|---|:-:|:-:|
| Age | 0.84 / 0.89 | 0.80 / 0.72 |
| SpO₂ | 0.86 / 0.90 | 0.86 / 0.81 |
| Activity level | 0.82 / 0.84 | 0.76 / 0.71 |

### Read these numbers with care

- The data comes from a formula in `heart/data.py`. The scores show how well the models recovered that formula, and the scores near 100% reflect how clean it is.
- Age is the strongest input. Set it for every device (`PUT /devices/{id}/profile`).
- Recall on the held-out patients (0.88) is a little under the 90% the threshold was tuned for.
- A device that reports no activity level while its wearer exercises will look higher-risk than it is.
- Averages use whatever arrived in the last 10 minutes. After a longer gap, the score rests on the current reading alone.

## API

| Method | Path | Purpose |
|---|---|---|
| `POST` | `/predict` | Score and store a reading |
| `POST` | `/simulate` | Score a hypothetical case without storing it |
| `POST` | `/ecg` | Heart rate and HRV from a raw ECG trace |
| `GET` | `/devices` | Known devices |
| `GET`/`PUT` | `/devices/{id}/profile` | Age and sex for a device |
| `GET` | `/latest/{id}`, `/readings/{id}`, `/stats/{id}` | Stored data |
| `GET` | `/model` | Model metadata and metrics |
| `GET` | `/health` | 200 when the model is loaded, otherwise 503 |

```bash
curl -X POST http://localhost:8000/predict -H "Content-Type: application/json" \
  -d '{"device_id":"ESP32_001","age":64,"sex":1,"heart_rate_bpm":96,"spo2_percent":95.5,"systolic_bp_mmhg":158,"diastolic_bp_mmhg":98}'
```

Only `device_id` and `heart_rate_bpm` are required. Without both blood pressure values the wearable-only model is used (`model_variant` in the response). Other missing inputs are filled with training medians and listed in `imputed_features`. Age and sex are remembered per device. Device IDs are up to 64 letters, digits, `_`, `.` or `-`, starting with a letter or digit. Values outside physical ranges, and timestamps before 2020 or more than 5 minutes in the future, are rejected with 422. Sending the same reading with the same `timestamp` again returns the first result without storing it twice.

`risk_level` is `low` (below that model's threshold), `elevated`, or `high` (0.8 and above). `alert` is true for `high` or for any vital-sign warning, which is worked out separately from the model.

### Settings

| Variable | Effect |
|---|---|
| `HEART_API_KEY` | When set, every route except `/` and `/health` needs an `X-API-Key` header |
| `HEART_CORS_ORIGINS` | Comma-separated browser origins to allow (none by default) |
| `HEART_ALLOWED_HOSTS` | Extra host names the API answers to. IP addresses, `localhost` and `api` always work; other names get 400 |
| `STREAMLIT_SERVER_ALLOWED_HOSTS` | Host names the dashboard answers to (default: this computer only, see `.streamlit/config.toml`) |
| `HEART_DB` | Database file (default `data/monitor.db`) |
| `API_URL` | Where the dashboard and simulator find the API |

## Connecting real hardware

`STARTUP.py` listens on this computer only. To accept readings from a device on your network, set a key and bind to all interfaces:

```powershell
$env:HEART_API_KEY = "choose-a-long-random-value"
python -m uvicorn server.main:app --host 0.0.0.0 --port 8000
```

Traffic is plain HTTP, so the key and readings are visible to others on the network. Use this only on a network you trust.

`/ecg` returns no heart rate when the detected beats do not resemble each other (noise or a loose electrode). The dashboard does not plot ECG, and the models do not use it.

No firmware is included. A typical build is an ESP32 with a MAX30102 (heart rate, SpO₂; I²C on GPIO 21/22) and a temperature sensor (GPIO 4), posting the JSON above. Those sensors do not measure blood pressure, so leave it out unless you have a cuff reading.

## Development

```bash
pip install -r requirements-dev.txt
ruff check .
pytest
```

Regenerate data and retrain with `python -m heart.data` and then `python -m heart.train`; check the data with `python scripts/validate_dataset.py`. The saved model is a pickle, so scikit-learn is pinned; retrain after upgrading it. Only load model files you trust.
