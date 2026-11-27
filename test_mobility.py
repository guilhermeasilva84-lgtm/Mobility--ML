import csv
import io
import tempfile
import unittest
from datetime import date
from pathlib import Path
from unittest.mock import Mock

import numpy as np
import pandas as pd
from fastapi.testclient import TestClient

from mobility.api import create_app
from mobility.cloud import export_plan, publish
from mobility.features import FEATURES, design, history_for_target
from mobility.train import ARTIFACTS, conformal_quantile, interval


class TestTimeSeries(unittest.TestCase):
    def test_features_align_days_and_last_hour(self):
        history = np.arange(168, dtype=float)
        features, baseline = design(date(2012, 11, 8), history)
        self.assertEqual(list(features.columns), list(FEATURES))
        self.assertEqual(features["hour"].tolist(), list(range(24)))
        self.assertEqual(features["last_hour"].tolist(), [167] * 24)
        self.assertEqual(features["lag_24"].tolist(), list(range(144, 168)))
        np.testing.assert_array_equal(baseline, np.arange(24))

    def test_history_never_uses_target_date(self):
        day = date(2012, 11, 8)
        index = pd.date_range("2012-11-01", "2012-11-08 23:00", freq="h")
        series = pd.Series(np.arange(len(index), dtype=float), index=index)
        previous = history_for_target(series, day)
        series.loc["2012-11-08"] = 999999
        np.testing.assert_array_equal(history_for_target(series, day), previous)

    def test_missing_weekly_reference_falls_back_without_using_future(self):
        history = np.arange(168, dtype=float)
        history[3::24] = np.nan
        _, baseline = design(date(2012, 11, 8), history)
        self.assertEqual(baseline[3], 156)
        self.assertEqual(baseline[4], 4)

    def test_conformal_rank_and_nonnegative_bounds(self):
        self.assertEqual(conformal_quantile(np.arange(10)), 9)
        low, high = interval(np.array([1, 100]), np.array([0, 6]), [2.5, 2, 1, 1])
        np.testing.assert_array_equal(low, [0, 80])
        np.testing.assert_array_equal(high, [4, 120])

    def test_export_plan_is_stable_and_has_typed_rows(self):
        destination = "meu-projeto.ml.previsoes"
        plan, values = export_plan(destination, "us")
        repeated, _ = export_plan(destination, "US")
        self.assertEqual(plan, repeated)
        self.assertEqual(plan["write_disposition"], "WRITE_APPEND")
        self.assertEqual(len(values), plan["rows"])
        self.assertIsInstance(values[0]["actual"], int)
        self.assertNotEqual(plan["job_id"], export_plan(destination + "2", "US")[0]["job_id"])
        with self.assertRaises(ValueError):
            export_plan("projeto.dataset.tabela;outro", "US")

    def test_bigquery_upload_reuses_job_on_conflict(self):
        try:
            from google.api_core.exceptions import Conflict
        except ImportError:
            self.skipTest("Instale requirements-cloud.txt para testar o SDK BigQuery.")
        plan, values = export_plan("meu-projeto.ml.previsoes", "US")
        client = Mock()
        client.load_table_from_json.side_effect = Conflict("Job já existe")
        job = client.get_job.return_value
        job.state = "DONE"
        job.output_rows = len(values)
        result = publish(plan, values, client)
        client.get_job.assert_called_once_with(plan["job_id"], location="US")
        job.result.assert_called_once_with(timeout=120)
        self.assertEqual(result["output_rows"], len(values))
        self.assertEqual(client.load_table_from_json.call_args.kwargs["job_config"].schema[1].field_type, "DATETIME")


class TestAPI(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        temporary = tempfile.TemporaryDirectory()
        cls.addClassCleanup(temporary.cleanup)
        app = create_app(Path(temporary.name) / "monitor.db")
        cls.client = cls.enterClassContext(TestClient(app))
        cls.predictor = app.state.predictor
        cls.sample = cls.client.get("/api/v1/backtest/2012-11-08").json()

    def test_health_ui_docs_and_csv_are_served(self):
        self.assertEqual(self.client.get("/api/v1/health").json()["status"], "ok")
        self.assertIn("Mobility ML", self.client.get("/").text)
        self.assertIn("Registrar no monitor", self.client.get("/app.js").text)
        docs = self.client.get("/docs")
        self.assertEqual(docs.status_code, 200)
        self.assertIn('/vendor/swagger-ui/swagger-ui-bundle.js', docs.text)
        self.assertEqual(self.client.get("/vendor/swagger-ui/swagger-ui.css").status_code, 200)
        response = self.client.get("/api/v1/evaluation.csv")
        self.assertIn("attachment", response.headers["content-disposition"])
        rows = list(csv.DictReader(io.StringIO(response.text)))
        self.assertEqual(len(rows), self.predictor.evaluation["scores"]["model"]["n"])

    def test_replay_matches_frozen_eval_and_is_idempotent(self):
        self.assertEqual(len(self.sample["rows"]), 24)
        self.assertEqual(len(self.sample["history"]), 168)
        expected = pd.read_csv(ARTIFACTS / "backtest.csv.gz")
        expected = expected[expected["timestamp"].str.startswith(self.sample["date"])]
        for _, row in expected.iterrows():
            point = self.sample["rows"][int(row["timestamp"][11:13])]
            for key in ("prediction", "lower", "upper", "baseline"):
                self.assertEqual(point[key], row[key])
        target = "/api/v1/replays/" + self.sample["date"]
        first = self.client.post(target)
        second = self.client.post(target)
        self.assertEqual(first.status_code, 200, first.text)
        self.assertEqual(first.json(), second.json())
        groups = self.client.get("/api/v1/monitor").json()["groups"]
        group = next(group for group in groups if group["source"] == "replay")
        self.assertEqual(group["forecasts"], 1)
        self.assertEqual(group["evaluated"], 1)

    def test_operational_prediction_and_observation_workflow(self):
        payload = {"date": self.sample["date"], "history": self.sample["history"]}
        if self.predictor.bundle["uses_weather"]:
            payload["weather"] = self.sample["weather"]
        prediction = self.client.post("/api/v1/forecasts", json=payload)
        self.assertEqual(prediction.status_code, 200, prediction.text)
        run_id = prediction.json()["id"]
        self.assertEqual(self.client.post("/api/v1/forecasts", json=payload).json()["id"], run_id)
        result = self.client.put(f"/api/v1/forecasts/{run_id}/actuals", json={"actual": self.sample["actual"]})
        self.assertEqual(result.status_code, 200, result.text)
        self.assertEqual(result.json()["metrics"]["model"]["n"], sum(row is not None for row in self.sample["actual"]))
        self.assertEqual(self.client.put(f"/api/v1/forecasts/{run_id}/actuals", json={"actual": self.sample["actual"]}).json(), result.json())
        rejected = self.client.put(f"/api/v1/forecasts/{run_id}/actuals", json={"actual": [0] * 24})
        self.assertEqual(rejected.status_code, 409)
        groups = self.client.get("/api/v1/monitor").json()["groups"]
        self.assertEqual(next(group for group in groups if group["source"] == "api")["evaluated"], 1)

    def test_invalid_forecasts_and_out_of_holdout_day(self):
        self.assertEqual(self.client.get("/api/v1/backtest/2012-09-02").status_code, 404)
        payload = {"date": "2012-11-08", "history": [None] * 168}
        self.assertEqual(self.client.post("/api/v1/forecasts", json=payload).status_code, 422)
        payload["history"] = [13] * 168
        payload["weather"] = {"date": payload["date"], "tmax_c": 10, "precip_mm": 0}
        self.assertEqual(self.client.post("/api/v1/forecasts", json=payload).status_code, 422)
        payload.pop("weather")
        payload["history"][20] = -1
        self.assertEqual(self.client.post("/api/v1/forecasts", json=payload).status_code, 422)

    def test_evaluation_partitions_and_metric_contract(self):
        data = self.client.get("/api/v1/evaluation").json()
        windows = list(data["windows"].values())
        self.assertTrue(all(previous[1] < current[0] for previous, current in zip(windows, windows[1:])))
        self.assertEqual(data["data"]["grid_hours"] - data["data"]["observed_hours"], data["data"]["missing_hours"])
        self.assertEqual(sum(entry.get("selected", False) for entry in data["validation"]), 1)
        self.assertGreater(data["relative_wape_improvement"], 0)
        self.assertTrue(0 <= data["coverage"] <= 1)
