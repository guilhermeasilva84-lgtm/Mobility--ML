import hashlib
import json
import math
import os

os.environ.setdefault("OMP_NUM_THREADS", "2")
os.environ.setdefault("OPENBLAS_NUM_THREADS", "1")

import joblib
import numpy as np
import pandas as pd
import sklearn
from sklearn.ensemble import HistGradientBoostingRegressor
from sklearn.metrics import mean_absolute_error, mean_squared_error, mean_poisson_deviance

from .data import DATA, ROOT, load_series, load_weather, sha256
from .features import FEATURES, WEATHER_FEATURES, design, history_for_target, weather_for_target

ARTIFACTS = ROOT / "artifacts"
WINDOWS = {
    "train": ("2011-01-08", "2012-06-30"),
    "validation": ("2012-07-01", "2012-08-31"),
    "calibration": ("2012-09-01", "2012-10-15"),
    "test": ("2012-10-16", "2012-12-31"),
}
BANDS = ("00–05h", "06–11h", "12–17h", "18–23h")
COVERAGE = .9
RANDOM_STATE = 73


def split_rows(series: pd.Series, weather: pd.DataFrame, start: str, end: str) -> pd.DataFrame:
    days = pd.date_range(start, end)
    rows = []
    for timestamp in days:
        day = timestamp.date()
        history = history_for_target(series, day)
        if np.isfinite(history[-24:]).sum() < 12:
            continue
        features, baseline = design(day, history, weather_for_target(weather, day))
        hours = pd.date_range(timestamp, periods=24, freq="h")
        features.insert(0, "timestamp", hours)
        features["actual"] = series.reindex(hours).to_numpy(dtype=float)
        features["baseline"] = baseline
        rows.append(features)
    return pd.concat(rows, ignore_index=True).dropna(subset=["actual"]).reset_index(drop=True)


def fitted(data, columns, leaves):
    model = HistGradientBoostingRegressor(
        loss="poisson", max_iter=235, learning_rate=.065, max_leaf_nodes=leaves,
        min_samples_leaf=24, l2_regularization=1.1, random_state=RANDOM_STATE,
        early_stopping=False,
    )
    return model.fit(data[list(columns)], data["actual"])


def integer_points(values: np.ndarray) -> np.ndarray:
    return np.floor(np.maximum(values, 0) + .5).astype(int)


def scores(actual, prediction) -> dict:
    actual, prediction = np.asarray(actual), np.asarray(prediction)
    error = np.abs(actual - prediction)
    return {
        "mae": float(mean_absolute_error(actual, prediction)),
        "rmse": float(math.sqrt(mean_squared_error(actual, prediction))),
        "wape": float(error.sum() / actual.sum()) if actual.sum() else None,
        "bias": float(np.mean(prediction - actual)),
        "poisson_deviance": float(mean_poisson_deviance(actual, np.maximum(.01, prediction))),
        "n": len(actual),
    }


def grouped_quantiles(calibration: pd.DataFrame, prediction: np.ndarray) -> list[float]:
    scaled = np.abs(calibration["actual"].to_numpy() - prediction) / np.sqrt(np.maximum(prediction, 1))
    return [
        conformal_quantile(scaled[calibration["hour"].to_numpy() // 6 == group])
        for group in range(4)
    ]


def conformal_quantile(values: np.ndarray) -> float:
    n = len(values)
    if n < 10:
        raise ValueError("Amostras insuficientes para calibrar a faixa.")
    rank = min(n, math.ceil((n + 1) * COVERAGE))
    return float(np.partition(values, rank - 1)[rank - 1])


def interval(prediction: np.ndarray, hours: np.ndarray, quants: list[float]) -> tuple[np.ndarray, np.ndarray]:
    radius = np.asarray(quants)[hours.astype(int) // 6] * np.sqrt(np.maximum(prediction, 1))
    return np.floor(np.maximum(prediction - radius, 0)).astype(int), np.ceil(prediction + radius).astype(int)


def daily_bootstrap(rows: pd.DataFrame) -> dict:
    dates = pd.date_range(*WINDOWS["test"])
    days = rows.assign(day=rows["timestamp"].dt.normalize()).groupby("day").agg(
        demand=("actual", "sum"), error=("abs_error", "sum"), seasonal=("baseline_error", "sum"),
    ).reindex(dates, fill_value=0).to_numpy()
    random = np.random.default_rng(RANDOM_STATE)
    block_size = min(7, len(days))
    starts = random.integers(0, len(days) - block_size + 1, size=(1500, math.ceil(len(days) / block_size)))
    selected = (starts[:, :, None] + np.arange(block_size)).reshape(len(starts), -1)[:, :len(days)]
    totals = days[selected].sum(axis=1)
    improvements = (totals[:, 2] - totals[:, 1]) / totals[:, 2]
    low, high = np.quantile(improvements, [.025, .975])
    return {"samples": 1500, "block_days": block_size, "relative_wape_improvement_95": [float(low), float(high)]}


def analyze(test: pd.DataFrame, validation: list[dict], bundle: dict, provenance: dict) -> dict:
    actual = test["actual"]
    model = scores(actual, test["prediction"])
    baseline = scores(actual, test["baseline"])
    segments = []
    for name, subset in list(test.groupby("period", sort=False)) + [
        ("Dias úteis (seg–sex)", test[test["weekday"] < 5]),
        ("Fim de semana", test[test["weekday"] > 4]),
    ]:
        segments.append({
            "name": name, "model": scores(subset["actual"], subset["prediction"]),
            "baseline": scores(subset["actual"], subset["baseline"]),
            "coverage": float(subset["covered"].mean()),
        })
    worst = test.groupby(test["timestamp"].dt.date)["abs_error"].mean().idxmax()
    health = []
    for previous, current in test.groupby(pd.Grouper(key="timestamp", freq="7D", origin="start_day")):
        if not current.empty:
            metric = scores(current["actual"], current["prediction"])
            last = min(previous + pd.Timedelta(days=6), pd.Timestamp(WINDOWS["test"][1]))
            health.append({"from": previous.date().isoformat(), "to": last.date().isoformat(),
                           "wape": metric["wape"], "coverage": float(current["covered"].mean()), "n": len(current)})
    return {
        "version": bundle["version"], "estimator": "HistGradientBoostingRegressor · Poisson",
        "sklearn": sklearn.__version__, "windows": WINDOWS, "data": provenance,
        "training_features": bundle["features"], "uses_weather": bundle["uses_weather"],
        "scores": {"model": model, "baseline": baseline},
        "relative_wape_improvement": (baseline["wape"] - model["wape"]) / baseline["wape"],
        "nominal_coverage": COVERAGE, "coverage": float(test["covered"].mean()),
        "interval_mean_width": float((test["upper"] - test["lower"]).mean()),
        "holdout_days": int(test["timestamp"].dt.date.nunique()),
        "validation": validation, "segments": segments, "bootstrap": daily_bootstrap(test),
        "weekly_tracking": health, "worst_day": str(worst),
    }


def train():
    ARTIFACTS.mkdir(parents=True, exist_ok=True)
    series, weather = load_series(), load_weather()
    provenance = json.loads((DATA / "provenance.json").read_text())
    partitions = {name: split_rows(series, weather, *window) for name, window in WINDOWS.items()}
    provenance["labeled_hours_by_window"] = {name: len(data) for name, data in partitions.items()}
    demand_features = [column for column in FEATURES if column not in WEATHER_FEATURES]
    candidates = [
        ("HGB · 15 folhas", demand_features, 15, False),
        ("HGB · 31 folhas", demand_features, 31, False),
        ("HGB · 31 folhas + NOAA", list(FEATURES), 31, True),
        ("HGB · 63 folhas + NOAA", list(FEATURES), 63, True),
    ]
    validation = [{
        "name": "Referência sazonal", **scores(partitions["validation"]["actual"], partitions["validation"]["baseline"]),
    }]
    for label, cols, leaves, uses_weather in candidates:
        model = fitted(partitions["train"], cols, leaves)
        values = integer_points(model.predict(partitions["validation"][cols]))
        validation.append({"name": label, **scores(partitions["validation"]["actual"], values)})
    best_index = min(range(len(candidates)), key=lambda index: validation[index + 1]["wape"])
    label, columns, leaves, uses_weather = candidates[best_index]
    validation[best_index + 1]["selected"] = True
    refit = pd.concat([partitions["train"], partitions["validation"]], ignore_index=True)
    model = fitted(refit, columns, leaves)
    calibration = partitions["calibration"]
    quants = grouped_quantiles(calibration, integer_points(model.predict(calibration[columns])))
    model_file = ARTIFACTS / "estimator.joblib"
    joblib.dump(model, model_file, compress=3)
    digest = sha256(model_file)
    fingerprint = hashlib.sha256(json.dumps([digest, columns, quants, COVERAGE]).encode()).hexdigest()
    bundle = {
        "version": f"hgb-{fingerprint[:12]}", "sha256": digest, "estimator_file": model_file.name,
        "features": columns, "uses_weather": uses_weather, "quantiles": quants,
        "nominal_coverage": COVERAGE, "sklearn": sklearn.__version__, "variant": label,
    }
    (ARTIFACTS / "bundle.json").write_text(json.dumps(bundle, ensure_ascii=False, indent=2) + "\n")
    test = partitions["test"].copy()
    test["prediction"] = integer_points(model.predict(test[columns]))
    test["lower"], test["upper"] = interval(test["prediction"].to_numpy(), test["hour"].to_numpy(), quants)
    test["covered"] = test["actual"].between(test["lower"], test["upper"])
    test["abs_error"] = (test["actual"] - test["prediction"]).abs()
    test["baseline_error"] = (test["actual"] - test["baseline"]).abs()
    test["period"] = test["hour"].astype(int).map(lambda hour: BANDS[hour // 6])
    test[["timestamp", "actual", "prediction", "lower", "upper", "baseline"]].to_csv(
        ARTIFACTS / "backtest.csv.gz", index=False, compression={"method": "gzip", "mtime": 0},
    )
    report = analyze(test, validation, bundle, provenance)
    (ARTIFACTS / "evaluation.json").write_text(json.dumps(report, ensure_ascii=False, indent=2) + "\n")
    print(json.dumps({
        "chosen": label, "version": bundle["version"], "scores": report["scores"],
        "coverage": report["coverage"], "relative_improvement": report["relative_wape_improvement"],
    }, ensure_ascii=False, indent=2))


if __name__ == "__main__":
    train()
