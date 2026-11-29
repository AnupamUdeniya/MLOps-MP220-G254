
from contextlib import asynccontextmanager
from datetime import datetime, timezone
from pathlib import Path
import json
import logging
import sys

import joblib
import pandas as pd
from fastapi import FastAPI, Request
from pydantic import BaseModel, ConfigDict, Field


MODEL_PATH = Path(__file__).resolve().parents[1] / "models" / "model.joblib"


# JSON logging formatter
class JsonFormatter(logging.Formatter):
    def format(self, record: logging.LogRecord) -> str:
        log_data = {
            "timestamp": datetime.fromtimestamp(
                record.created, timezone.utc
            ).isoformat(),
            "level": record.levelname,
            **record.msg,
        }
        return json.dumps(log_data)


# Configure application logger to write to stdout
logger = logging.getLogger("mp220_api")
logger.setLevel(logging.INFO)
logger.handlers.clear()
logger.propagate = False

console_handler = logging.StreamHandler(sys.stdout)
console_handler.setFormatter(JsonFormatter())
logger.addHandler(console_handler)


class PredictionInput(BaseModel):
    model_config = ConfigDict(extra="forbid", allow_inf_nan=False)

    panel_area_m2: float
    sunshine_hours: float
    temp_c: float = Field(ge=6)
    dust_days: float = Field(le=50)
    panel_age_yr: float
    cloud_cover_pct: float
    roof_type: str
    area: str


@asynccontextmanager
async def lifespan(app: FastAPI):
    app.state.model = joblib.load(MODEL_PATH)
    yield


app = FastAPI(title="MP220 Solar Energy API", lifespan=lifespan)


@app.get("/health")
def health() -> dict[str, str]:
    return {"status": "ok"}


@app.post("/predict")
def predict(payload: PredictionInput, request: Request) -> dict[str, float]:
    features = pd.DataFrame([payload.model_dump()])
    energy_kwh = float(request.app.state.model.predict(features)[0])
    prediction = max(0.0, energy_kwh)

    logger.info({
        "event": "prediction_completed",
        "prediction": prediction,
        "status": "success",
    })

    return {"prediction": prediction}
