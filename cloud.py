"""Publicação explícita dos resultados de teste no Google BigQuery."""
import argparse
import hashlib
import json
import re

import pandas as pd

from .train import ARTIFACTS

TABLE = re.compile(r"[a-z][a-z0-9-]{4,28}[a-z0-9]\.[A-Za-z_][A-Za-z_0-9]{0,1023}\.[A-Za-z_][A-Za-z_0-9]{0,1023}")
SCHEMA = [
    ("version", "STRING"), ("timestamp_local", "DATETIME"), ("actual", "INTEGER"),
    ("prediction", "INTEGER"), ("baseline", "INTEGER"), ("lower", "INTEGER"), ("upper", "INTEGER"),
]


def export_plan(destination: str, location: str) -> tuple[dict, list[dict]]:
    if not TABLE.fullmatch(destination):
        raise ValueError("Informe a tabela no formato projeto.dataset.tabela.")
    evaluation = json.loads((ARTIFACTS / "evaluation.json").read_text())
    frame = pd.read_csv(ARTIFACTS / "backtest.csv.gz")
    frame.rename(columns={"timestamp": "timestamp_local"}, inplace=True)
    frame.insert(0, "version", evaluation["version"])
    frame["actual"] = frame["actual"].astype(int)
    rows = frame.to_dict(orient="records")
    digest = hashlib.sha256(json.dumps(rows, sort_keys=True).encode()).hexdigest()
    job_digest = hashlib.sha256(f"{destination}:{location.upper()}:{digest}".encode()).hexdigest()[:24]
    return {
        "destination": destination, "location": location.upper(), "job_id": f"mobility_ml_{job_digest}",
        "rows": len(rows), "version": evaluation["version"], "data_sha256": digest,
        "write_disposition": "WRITE_APPEND",
    }, rows


def publish(plan: dict, rows: list[dict], client=None):
    from google.api_core.exceptions import Conflict
    from google.cloud import bigquery

    if client is None:
        project = plan["destination"].split(".", 1)[0]
        client = bigquery.Client(project=project, location=plan["location"])
    config = bigquery.LoadJobConfig(
        schema=[bigquery.SchemaField(name, kind, mode="REQUIRED") for name, kind in SCHEMA],
        write_disposition=bigquery.WriteDisposition.WRITE_APPEND,
    )
    try:
        job = client.load_table_from_json(
            rows, plan["destination"], location=plan["location"], job_id=plan["job_id"], job_config=config,
        )
    except Conflict:
        job = client.get_job(plan["job_id"], location=plan["location"])
    job.result(timeout=120)
    return {**plan, "state": job.state, "output_rows": job.output_rows}


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--table", required=True, help="Projeto, dataset e tabela de destino.")
    parser.add_argument("--location", default="US")
    parser.add_argument("--execute", action="store_true", help="Envia dados usando Application Default Credentials.")
    args = parser.parse_args()
    try:
        plan, rows = export_plan(args.table, args.location)
        result = publish(plan, rows) if args.execute else {**plan, "state": "dry_run"}
    except (ValueError, ImportError) as error:
        parser.exit(2, f"{error}\n")
    print(json.dumps(result, ensure_ascii=False, indent=2))


if __name__ == "__main__":
    main()
