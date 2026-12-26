"""HTTP API: ingest readings, score them, serve history.

Run with: python -m uvicorn server.main:app
Environment: HEART_DB, HEART_API_KEY (optional), HEART_CORS_ORIGINS and HEART_ALLOWED_HOSTS
(optional, comma separated).
"""

import ipaddress
import logging
import os
import secrets
from contextlib import asynccontextmanager
from datetime import UTC, datetime, timedelta
from typing import Annotated
from urllib.parse import urlsplit

from fastapi import APIRouter, Depends, FastAPI, HTTPException, Path, Query, Request
from fastapi.exceptions import RequestValidationError
from fastapi.middleware.cors import CORSMiddleware
from fastapi.responses import JSONResponse
from fastapi.security import APIKeyHeader
from pydantic import BaseModel, ConfigDict, Field, FiniteFloat, field_validator

from heart import config, ecg
from heart.alerts import vital_alerts
from heart.features import window_start
from heart.model import RiskModel
from heart.store import Store

log = logging.getLogger("heart.api")


def bounded(name: str, default=..., **extra):
    low, high = config.VALID_RANGES[name]
    return Field(default, ge=low, le=high, allow_inf_nan=False, **extra)


# Must start with a letter or digit: "." and ".." would be treated as URL path segments.
DEVICE_ID = r"^[A-Za-z0-9][A-Za-z0-9_.-]{0,63}$"
EARLIEST = datetime(2020, 1, 1, tzinfo=UTC)  # older means the device clock was never set
DeviceId = Annotated[str, Path(pattern=DEVICE_ID)]
Limit = Annotated[int, Query(ge=1, le=1000)]


class Reading(BaseModel):
    """One sample from a device. Unknown extra fields are ignored."""

    device_id: str = Field(pattern=DEVICE_ID)
    timestamp: datetime | None = Field(None, description="Defaults to server time. Naive means UTC.")
    heart_rate_bpm: float = bounded("heart_rate_bpm")
    spo2_percent: float | None = bounded("spo2_percent", None)
    body_temperature_c: float | None = bounded("body_temperature_c", None)
    systolic_bp_mmhg: float | None = bounded("systolic_bp_mmhg", None)
    diastolic_bp_mmhg: float | None = bounded("diastolic_bp_mmhg", None)
    activity_level: int | None = bounded("activity_level", None)
    age: float | None = bounded("age", None)
    sex: int | None = bounded("sex", None, description="0 female, 1 male")
    ecg_signal_quality: float | None = Field(None, ge=0, le=100, allow_inf_nan=False)

    @field_validator("timestamp")
    @classmethod
    def to_utc(cls, value: datetime | None) -> datetime | None:
        if value is None:
            return None
        value = value.replace(tzinfo=UTC) if value.tzinfo is None else value
        # Check before converting: converting year 1 with a +offset overflows.
        if value < EARLIEST:
            raise ValueError("timestamp is before 2020; check the device clock")
        if value > datetime.now(UTC) + timedelta(minutes=5):
            raise ValueError("timestamp is in the future; check the device clock")
        return value.astimezone(UTC)


class Profile(BaseModel):
    model_config = ConfigDict(extra="forbid")
    age: float | None = bounded("age", None)
    sex: int | None = bounded("sex", None)


class EcgSegment(BaseModel):
    samples: list[FiniteFloat] = Field(min_length=300, max_length=60_000)
    sampling_rate: int = Field(200, ge=100, le=1000)


class Simulation(BaseModel):
    """A what-if reading. Nothing is stored. Leave out blood pressure to see the wearable model."""

    heart_rate_bpm: float = bounded("heart_rate_bpm")
    spo2_percent: float = bounded("spo2_percent")
    body_temperature_c: float = bounded("body_temperature_c")
    systolic_bp_mmhg: float | None = bounded("systolic_bp_mmhg", None)
    diastolic_bp_mmhg: float | None = bounded("diastolic_bp_mmhg", None)
    activity_level: int = bounded("activity_level")
    age: float = bounded("age")
    sex: int = bounded("sex")


api_key_header = APIKeyHeader(name="X-API-Key", auto_error=False)


def require_key(key: str | None = Depends(api_key_header)) -> None:
    expected = os.getenv("HEART_API_KEY")
    if expected and not secrets.compare_digest((key or "").encode(), expected.encode()):
        raise HTTPException(401, "Missing or wrong X-API-Key")


def get_model(request: Request) -> RiskModel:
    if request.app.state.model is None:
        raise HTTPException(503, "Model unavailable. Run: python -m heart.train")
    return request.app.state.model


def get_store(request: Request) -> Store:
    return request.app.state.store


Model = Annotated[RiskModel, Depends(get_model)]
Db = Annotated[Store, Depends(get_store)]


@asynccontextmanager
async def lifespan(app: FastAPI):
    app.state.store = Store(config.database_path())
    try:
        app.state.model = RiskModel()
    except Exception:
        log.exception("Could not load the model")
        app.state.model = None
    yield


app = FastAPI(
    title="Heart Risk Monitor API",
    description="Educational prototype trained on synthetic data. Not a medical device.",
    version="2.0.0",
    lifespan=lifespan,
)
def known_host(header: str) -> bool:
    """Block DNS rebinding: a website can point its own domain name at this computer.

    That needs a domain name, so IP addresses are safe to accept. "api" is the Compose service.
    """
    try:
        name = urlsplit(f"//{header}").hostname or ""
        if name in {"localhost", "api", *os.getenv("HEART_ALLOWED_HOSTS", "").lower().split(",")} - {""}:
            return True
        ipaddress.ip_address(name)
    except ValueError:
        return False
    return True


@app.middleware("http")
async def check_host(request: Request, call_next):
    if not known_host(request.headers.get("host", "")):
        return JSONResponse({"detail": "Unknown host name. See HEART_ALLOWED_HOSTS."}, status_code=400)
    return await call_next(request)


origins = [o.strip() for o in os.getenv("HEART_CORS_ORIGINS", "").split(",") if o.strip()]
if origins:
    app.add_middleware(CORSMiddleware, allow_origins=origins, allow_methods=["*"], allow_headers=["*"])


@app.exception_handler(RequestValidationError)
def invalid_request(_: Request, error: RequestValidationError):
    """Don't echo the input back: NaN is not valid JSON and would turn a 422 into a 500."""
    detail = [{"loc": list(e["loc"]), "msg": e["msg"], "type": e["type"]} for e in error.errors()]
    return JSONResponse({"detail": detail}, status_code=422)


# Plain `def` endpoints run in a thread pool, so SQLite and inference don't block the event loop.
protected = APIRouter(dependencies=[Depends(require_key)])


@app.get("/")
def root():
    return {"service": "heart-risk-monitor", "docs": "/docs", "health": "/health"}


@app.get("/health")
def health(request: Request):
    if request.app.state.model is None:
        raise HTTPException(503, "Model not loaded")
    return {"status": "ok", "model": request.app.state.model.description}


@protected.get("/model")
def model_card(model: Model):
    return model.metadata


@protected.post("/predict")
def predict(reading: Reading, model: Model, store: Db):
    moment = reading.timestamp or datetime.now(UTC)
    timestamp = moment.isoformat(timespec="microseconds")
    values = reading.model_dump(exclude={"device_id", "timestamp"})
    if values["age"] is not None or values["sex"] is not None:
        store.save_profile(reading.device_id, values["age"], values["sex"])
    profile = store.profile(reading.device_id)
    values = {**values, **{k: v for k, v in profile.items() if values[k] is None}}

    # A device that lost the reply sends the same reading again: answer it, don't count it twice.
    stored = store.find(reading.device_id, timestamp, values)
    if stored:
        return {"device_id": reading.device_id, "timestamp": timestamp, **stored}

    since = window_start(moment).isoformat(timespec="microseconds")
    earlier = store.earlier(reading.device_id, since, timestamp)
    result = model.score(values, earlier)
    result["alerts"] = vital_alerts(values)
    result["alert"] = result["risk_level"] == "high" or any(
        a["severity"] != "info" for a in result["alerts"]
    )
    shown = min(max(result["risk_score"], 0.001), 0.999)  # a model is never certain
    result["message"] = f"{result['risk_level'].title()} risk (score {shown:.1%})"
    store.save(reading.device_id, timestamp, values, result)
    return {"device_id": reading.device_id, "timestamp": timestamp, **result}


@protected.post("/simulate")
def simulate(case: Simulation, model: Model):
    """Score a hypothetical steady state: recent averages equal the given values."""
    values = case.model_dump()
    result = model.score(values, [])
    result["alerts"] = vital_alerts(values)
    return result


@protected.post("/ecg")
def analyse_ecg(segment: EcgSegment):
    try:
        return ecg.analyse(segment.samples, segment.sampling_rate)
    except ValueError as error:
        raise HTTPException(422, str(error)) from error


@protected.get("/devices")
def devices(store: Db):
    return store.devices()


@protected.get("/devices/{device_id}/profile")
def get_profile(device_id: DeviceId, store: Db):
    return store.profile(device_id)


@protected.put("/devices/{device_id}/profile")
def put_profile(device_id: DeviceId, profile: Profile, store: Db):
    store.save_profile(device_id, profile.age, profile.sex)
    return store.profile(device_id)


@protected.get("/readings/{device_id}")
def readings(device_id: DeviceId, store: Db, limit: Limit = 100):
    return store.history(device_id, limit)


@protected.get("/latest/{device_id}")
def latest(device_id: DeviceId, store: Db):
    rows = store.history(device_id, 1)
    if not rows:
        raise HTTPException(404, "No readings for this device")
    return rows[0]


@protected.get("/stats/{device_id}")
def stats(device_id: DeviceId, store: Db):
    return store.stats(device_id)


app.include_router(protected)
