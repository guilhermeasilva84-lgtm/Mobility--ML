import gzip
import os
from contextlib import asynccontextmanager
from datetime import date, timedelta
from pathlib import Path
from typing import Annotated
from uuid import UUID

import numpy as np
from fastapi import APIRouter, FastAPI, HTTPException, Response
from fastapi.openapi.docs import get_swagger_ui_html
from fastapi.staticfiles import StaticFiles
from pydantic import BaseModel, ConfigDict, Field, model_validator
from starlette.requests import Request

from .data import ROOT
from .features import FORECAST_HOURS, HISTORY_HOURS
from .monitor import Monitor, ObservationConflict
from .predictor import Predictor, measure
from .train import ARTIFACTS

Count = Annotated[int, Field(strict=True, ge=0, le=1_000_000)]
History = Annotated[list[Count | None], Field(min_length=HISTORY_HOURS, max_length=HISTORY_HOURS)]
Observed = Annotated[list[Count | None], Field(min_length=FORECAST_HOURS, max_length=FORECAST_HOURS)]
routes = APIRouter(prefix="/api/v1")


class WeatherSnapshot(BaseModel):
    model_config = ConfigDict(extra="forbid")
    date: date
    tmax_c: Annotated[float, Field(ge=-60, le=65, allow_inf_nan=False)]
    precip_mm: Annotated[float, Field(ge=0, le=500, allow_inf_nan=False)]


class ForecastInput(BaseModel):
    model_config = ConfigDict(extra="forbid")
    date: date
    history: History
    weather: WeatherSnapshot | None = None

    @model_validator(mode="after")
    def check_origin(self):
        if not 1900 <= self.date.year <= 2100:
            raise ValueError("Use uma data entre 1900 e 2100.")
        if sum(value is not None for value in self.history[-24:]) < 12:
            raise ValueError("Forneça ao menos 12 contagens nas últimas 24 horas.")
        if self.weather is not None and self.weather.date != self.date - timedelta(days=2):
            raise ValueError("A observação meteorológica deve ser de dois dias antes da data prevista.")
        return self


class OutcomeInput(BaseModel):
    model_config = ConfigDict(extra="forbid")
    actual: Observed

    @model_validator(mode="after")
    def check_observations(self):
        if not any(value is not None for value in self.actual):
            raise ValueError("Informe pelo menos uma contagem observada.")
        return self


@routes.get("/health", tags=["Sistema"])
def health(request: Request):
    return {"status": "ok", "model": request.app.state.predictor.version}


@routes.get("/evaluation", tags=["Avaliação"])
def evaluation(request: Request):
    return request.app.state.predictor.evaluation


@routes.get("/evaluation.csv", tags=["Avaliação"])
def evaluation_csv():
    content = gzip.decompress((ARTIFACTS / "backtest.csv.gz").read_bytes())
    return Response(content, media_type="text/csv", headers={
        "Content-Disposition": 'attachment; filename="mobility-ml-backtest.csv"',
    })


@routes.get("/backtest/dates", tags=["Avaliação"])
def backtest_dates(request: Request):
    predictor = request.app.state.predictor
    return {"dates": predictor.dates, "suggested": "2012-11-08", "worst": predictor.evaluation["worst_day"]}


def historic_case(day, predictor):
    try:
        return predictor.case(day)
    except LookupError as error:
        raise HTTPException(404, str(error)) from error


@routes.get("/backtest/{day}", tags=["Avaliação"])
def backtest(day: date, request: Request):
    forecast, actual, history = historic_case(day, request.app.state.predictor)
    return {
        **forecast, "actual": actual, "history": history, "metrics": measure(actual, forecast["rows"]),
        "source": "replay",
    }


@routes.post("/replays/{day}", tags=["Monitoramento"])
def record_replay(day: date, request: Request):
    forecast, actual, _ = historic_case(day, request.app.state.predictor)
    run_id = request.app.state.monitor.save("replay", {"date": forecast["date"]}, forecast, actual)
    return {"id": run_id, "date": forecast["date"], "metrics": measure(actual, forecast["rows"])}


@routes.post("/forecasts", tags=["Inferência"])
def forecast(data: ForecastInput, request: Request):
    predictor = request.app.state.predictor
    if predictor.bundle["uses_weather"] and data.weather is None:
        raise HTTPException(422, "Esta versão do modelo requer um instantâneo meteorológico do dia D−2.")
    weather = (data.weather.tmax_c, data.weather.precip_mm) if data.weather else (np.nan, np.nan)
    result = predictor.forecast(data.date, data.history, weather)
    run_id = request.app.state.monitor.save("api", data.model_dump(mode="json"), result)
    return {**result, "id": run_id, "source": "api"}


@routes.put("/forecasts/{run_id}/actuals", tags=["Monitoramento"])
def actuals(run_id: UUID, data: OutcomeInput, request: Request):
    try:
        return {"id": run_id.hex, "metrics": request.app.state.monitor.observe(run_id.hex, data.actual)}
    except LookupError as error:
        raise HTTPException(404, str(error)) from error
    except ObservationConflict as error:
        raise HTTPException(409, str(error)) from error


@routes.get("/monitor", tags=["Monitoramento"])
def monitor(request: Request):
    return request.app.state.monitor.overview()


def create_app(runtime: Path | None = None):
    @asynccontextmanager
    async def lifespan(current: FastAPI):
        current.state.predictor = Predictor()
        db_path = runtime or Path(os.getenv("MOBILITY_DB", str(ROOT / "runtime" / "monitor.db")))
        current.state.monitor = Monitor(db_path)
        yield

    app = FastAPI(
        title="Mobility ML", version="1.0.0", lifespan=lifespan, docs_url=None, redoc_url=None,
        description=(
            "Previsão do dia seguinte para Capital Bikeshare. "
            "Os 168 valores são as horas D−7 00h até D−1 23h, em horário civil de Washington, D.C. "
            "A presença de null representa ausência de medição."
        ),
    )
    app.include_router(routes)

    @app.get("/docs", include_in_schema=False)
    def documentation():
        assets = "/vendor/swagger-ui"
        return get_swagger_ui_html(
            openapi_url=app.openapi_url, title="Mobility ML · API",
            swagger_js_url=f"{assets}/swagger-ui-bundle.js",
            swagger_css_url=f"{assets}/swagger-ui.css",
            swagger_favicon_url=f"{assets}/favicon-32x32.png",
        )

    app.mount("/", StaticFiles(directory=ROOT / "web", html=True), name="dashboard")
    return app


app = create_app()
