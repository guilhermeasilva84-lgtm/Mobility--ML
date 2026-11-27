import argparse
import hashlib
import json
import shutil
import tempfile
from pathlib import Path
from urllib.request import Request, urlopen
from zipfile import ZipFile

import pandas as pd

ROOT = Path(__file__).resolve().parents[1]
DATA = ROOT / "data" / "processed"
RAW = ROOT / "data" / "raw"
UCI_URL = "https://archive.ics.uci.edu/static/public/275/bike+sharing+dataset.zip"
AWS_URL = "https://noaa-ghcn-pds.s3.amazonaws.com/csv/by_station/USW00013743.csv"
START = "2011-01-01"
END = "2012-12-31"
STATION = "USW00013743"


def sha256(path: Path) -> str:
    with path.open("rb") as file:
        return hashlib.file_digest(file, "sha256").hexdigest()


def download(url: str, destination: Path) -> dict:
    with tempfile.NamedTemporaryFile(dir=destination.parent, delete=False) as file:
        temp_path = Path(file.name)
    try:
        with urlopen(Request(url, headers={"User-Agent": "MobilityML/1.0"}), timeout=35) as response:
            with temp_path.open("wb") as file:
                shutil.copyfileobj(response, file)
            provenance = {
                "url": url, "last_modified": response.headers.get("Last-Modified"),
                "etag": response.headers.get("ETag"), "bytes": temp_path.stat().st_size,
                "sha256": sha256(temp_path),
            }
        temp_path.replace(destination)
        return provenance
    finally:
        temp_path.unlink(missing_ok=True)


def prepare(uci: Path, noaa: Path, sources: dict | None = None) -> dict:
    DATA.mkdir(parents=True, exist_ok=True)
    with ZipFile(uci) as archive:
        with archive.open("hour.csv") as file:
            bikes = pd.read_csv(file, usecols=["dteday", "hr", "cnt"])
    date = pd.to_datetime(bikes.pop("dteday"), format="%Y-%m-%d")
    hours = bikes.pop("hr")
    if not hours.between(0, 23).all() or not bikes["cnt"].ge(0).all():
        raise ValueError("O arquivo UCI contém hora ou contagem inválida.")
    bikes.index = date + pd.to_timedelta(hours, unit="h")
    if bikes.index.has_duplicates or bikes.index.min().date().isoformat() != START:
        raise ValueError("A série UCI tem horários duplicados ou início inesperado.")
    calendar = pd.date_range(START, f"{END} 23:00", freq="h", name="timestamp")
    series = bikes.rename(columns={"cnt": "count"}).reindex(calendar)
    series["count"] = series["count"].astype("Int64")
    series.to_csv(DATA / "bike_hourly.csv.gz", compression={"method": "gzip", "mtime": 0})

    observations = pd.read_csv(
        noaa, usecols=["ID", "DATE", "ELEMENT", "DATA_VALUE", "Q_FLAG"],
        dtype={"ID": str, "DATE": str, "ELEMENT": str, "Q_FLAG": str},
    )
    valid = observations[
        (observations["ID"] == STATION) & observations["Q_FLAG"].isna()
        & observations["ELEMENT"].isin(["TMAX", "PRCP"])
        & observations["DATE"].between("20110101", "20121231")
    ].drop_duplicates(subset=["DATE", "ELEMENT"], keep="last")
    weather = valid.pivot(index="DATE", columns="ELEMENT", values="DATA_VALUE") / 10
    weather = weather.rename(columns={"TMAX": "tmax_c", "PRCP": "precip_mm"})
    weather.index = pd.to_datetime(weather.index, format="%Y%m%d")
    weather.index.name = "date"
    if weather.empty or not {"tmax_c", "precip_mm"} <= set(weather):
        raise ValueError("A estação não retornou as variáveis esperadas.")
    weather[["tmax_c", "precip_mm"]].to_csv(DATA / "noaa_daily.csv")
    metadata = {
        "demand_dataset": "Bike Sharing, Hadi Fanaee-T, UCI (2013), CC BY 4.0",
        "demand_doi": "https://doi.org/10.24432/C5W894",
        "weather_dataset": "NOAA GHCN-Daily", "station": STATION,
        "date_start": START, "date_end": END,
        "observed_hours": int(series["count"].count()), "grid_hours": len(series),
        "missing_hours": int(series["count"].isna().sum()), "weather_days": len(weather),
        "sources": sources or {
            "demand": {"url": UCI_URL, "sha256": sha256(uci)},
            "weather": {"url": AWS_URL, "sha256": sha256(noaa)},
        },
    }
    (DATA / "provenance.json").write_text(json.dumps(metadata, ensure_ascii=False, indent=2) + "\n")
    return metadata


def load_series() -> pd.Series:
    data = pd.read_csv(DATA / "bike_hourly.csv.gz", index_col="timestamp", parse_dates=["timestamp"])
    return data["count"].astype(float).asfreq("h")


def load_weather() -> pd.DataFrame:
    return pd.read_csv(DATA / "noaa_daily.csv", index_col="date", parse_dates=["date"])


def main():
    parser = argparse.ArgumentParser(description="Baixa e prepara a série histórica.")
    parser.add_argument("--local-noaa", type=Path, help="Arquivo NOAA já baixado. Usa o ZIP UCI local.")
    args = parser.parse_args()
    RAW.mkdir(parents=True, exist_ok=True)
    uci = RAW / "uci-bike-sharing.zip"
    if args.local_noaa:
        result = prepare(uci, args.local_noaa)
    else:
        with tempfile.TemporaryDirectory() as folder:
            noaa = Path(folder) / "noaa.csv"
            sources = {"demand": download(UCI_URL, uci), "weather": download(AWS_URL, noaa)}
            result = prepare(uci, noaa, sources)
    print(json.dumps(result, ensure_ascii=False, indent=2))


if __name__ == "__main__":
    main()
