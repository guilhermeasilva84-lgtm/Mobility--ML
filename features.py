from datetime import date, timedelta
from functools import lru_cache

import numpy as np
import pandas as pd
from pandas.tseries.holiday import USFederalHolidayCalendar

HISTORY_HOURS = 168
FORECAST_HOURS = 24
FEATURES = (
    "hour", "hour_sin", "hour_cos", "weekday", "weekend", "holiday",
    "year_sin", "year_cos", "lag_24", "lag_48", "lag_72", "lag_168",
    "same_hour_3d", "same_hour_7d", "last_hour", "mean_3h", "mean_24h",
    "mean_72h", "mean_168h", "peak_24h", "available_24h",
    "tmax_d2", "rain_d2",
)
WEATHER_FEATURES = ("tmax_d2", "rain_d2")


@lru_cache(maxsize=32)
def holidays(year: int) -> frozenset[date]:
    dates = USFederalHolidayCalendar().holidays(f"{year}-01-01", f"{year}-12-31")
    return frozenset(day.date() for day in dates)


def mean(values: np.ndarray, axis=None):
    count = np.sum(np.isfinite(values), axis=axis)
    total = np.nansum(values, axis=axis)
    return np.divide(total, count, out=np.full(np.shape(total), np.nan), where=(count != 0))


def weather_for_target(weather: pd.DataFrame, target: date) -> tuple[float, float]:
    timestamp = pd.Timestamp(target - timedelta(days=2))
    if timestamp not in weather.index:
        return np.nan, np.nan
    row = weather.loc[timestamp]
    return float(row["tmax_c"]), float(row["precip_mm"])


def history_for_target(series: pd.Series, target: date) -> np.ndarray:
    end = pd.Timestamp(target)
    timestamps = pd.date_range(end - pd.Timedelta(hours=HISTORY_HOURS), periods=HISTORY_HOURS, freq="h")
    return series.reindex(timestamps).to_numpy(dtype=float)


def design(target: date, history: np.ndarray, observed_weather=(np.nan, np.nan)) -> tuple[pd.DataFrame, np.ndarray]:
    if history.shape != (HISTORY_HOURS,):
        raise ValueError(f"São necessárias {HISTORY_HOURS} horas anteriores.")
    if np.count_nonzero(np.isfinite(history[-24:])) < 12:
        raise ValueError("Forneça pelo menos 12 contagens observadas nas últimas 24 horas.")
    frame = history.reshape(7, FORECAST_HOURS)
    hours = np.arange(FORECAST_HOURS)
    weekday = target.weekday()
    season = 2 * np.pi * (target.timetuple().tm_yday - 1) / 365.25
    day_mean = mean(history[-24:])
    features = pd.DataFrame({
        "hour": hours, "hour_sin": np.sin(hours * 2 * np.pi / 24),
        "hour_cos": np.cos(hours * 2 * np.pi / 24), "weekday": weekday,
        "weekend": weekday >= 5, "holiday": target in holidays(target.year),
        "year_sin": np.sin(season), "year_cos": np.cos(season),
        "lag_24": frame[-1], "lag_48": frame[-2], "lag_72": frame[-3], "lag_168": frame[0],
        "same_hour_3d": mean(frame[-3:], axis=0), "same_hour_7d": mean(frame, axis=0),
        "last_hour": history[-1], "mean_3h": mean(history[-3:]), "mean_24h": day_mean,
        "mean_72h": mean(history[-72:]), "mean_168h": mean(history),
        "peak_24h": np.nanmax(history[-24:]), "available_24h": np.isfinite(history[-24:]).sum(),
        "tmax_d2": observed_weather[0], "rain_d2": observed_weather[1],
    }, columns=FEATURES).astype(float)
    seasonal = np.where(np.isfinite(frame[0]), frame[0], mean(frame, axis=0))
    baseline = np.where(np.isfinite(seasonal), seasonal, day_mean)
    return features, np.floor(baseline + .5).astype(int)
