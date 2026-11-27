import json
from datetime import date, timedelta

import joblib
import numpy as np
import pandas as pd
import sklearn

from .data import load_series, load_weather, sha256
from .features import FORECAST_HOURS, design, history_for_target, weather_for_target
from .train import ARTIFACTS, integer_points, interval, scores


def list_counts(counts: np.ndarray) -> list[int | None]:
    return [int(value) if np.isfinite(value) else None for value in counts]


def measure(actual: list[int | None], rows: list[dict]) -> dict:
    included = [(value, row) for value, row in zip(actual, rows, strict=True) if value is not None]
    labels = [value for value, _ in included]
    points = [row["prediction"] for _, row in included]
    reference = [row["baseline"] for _, row in included]
    covered = [row["lower"] <= value <= row["upper"] for value, row in included]
    return {
        "model": scores(labels, points), "baseline": scores(labels, reference),
        "coverage": float(np.mean(covered)),
    }


class Predictor:
    def __init__(self):
        self.bundle = json.loads((ARTIFACTS / "bundle.json").read_text())
        path = ARTIFACTS / "estimator.joblib"
        if self.bundle["estimator_file"] != path.name or sha256(path) != self.bundle["sha256"]:
            raise RuntimeError("O arquivo do modelo não corresponde ao manifesto.")
        if self.bundle["sklearn"] != sklearn.__version__:
            raise RuntimeError(f"Use scikit-learn {self.bundle['sklearn']} ou treine um novo modelo.")
        self.model = joblib.load(path)
        actual_features = self.model.feature_names_in_.tolist()
        if actual_features != self.bundle["features"]:
            raise RuntimeError("O esquema do artefato não corresponde ao manifesto.")
        self.evaluation = json.loads((ARTIFACTS / "evaluation.json").read_text())
        if self.evaluation["version"] != self.version:
            raise RuntimeError("O relatório pertence a uma versão diferente do modelo.")
        test = pd.read_csv(ARTIFACTS / "backtest.csv.gz", parse_dates=["timestamp"])
        self.dates = sorted(set(test["timestamp"].dt.date))
        self.date_set = frozenset(self.dates)
        self.series, self.weather = load_series(), load_weather()

    @property
    def version(self) -> str:
        return self.bundle["version"]

    def forecast(self, day: date, history: list[int | None], weather=(np.nan, np.nan)) -> dict:
        columns, baseline = design(day, np.asarray(history, dtype=float), weather)
        point = integer_points(self.model.predict(columns[self.bundle["features"]]))
        lower, upper = interval(point, np.arange(FORECAST_HOURS), self.bundle["quantiles"])
        rows = [{
            "hour": hour, "prediction": int(point[hour]), "lower": int(lower[hour]),
            "upper": int(upper[hour]), "baseline": int(baseline[hour]),
        } for hour in range(FORECAST_HOURS)]
        return {"date": day.isoformat(), "version": self.version, "rows": rows, "nominal_coverage": self.bundle["nominal_coverage"]}

    def case(self, day: date) -> tuple[dict, list[int | None], list[int | None]]:
        if day not in self.date_set:
            raise LookupError("A data escolhida não pertence ao teste final com dados observados.")
        history = list_counts(history_for_target(self.series, day))
        weather = weather_for_target(self.weather, day)
        forecast = self.forecast(day, history, weather)
        if self.bundle["uses_weather"] and np.isfinite(weather).all():
            forecast["weather"] = {
                "date": (day - timedelta(days=2)).isoformat(), "tmax_c": weather[0], "precip_mm": weather[1],
            }
        hours = pd.date_range(pd.Timestamp(day), periods=FORECAST_HOURS, freq="h")
        actual = list_counts(self.series.reindex(hours).to_numpy(dtype=float))
        return forecast, actual, history
