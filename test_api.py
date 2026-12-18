import unittest

from app import create_app

EXAMPLE = {
    "sepal_length_cm": 5.1,
    "sepal_width_cm": 3.5,
    "petal_length_cm": 1.4,
    "petal_width_cm": 0.2,
}


class IrisApiTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.client = create_app().test_client()

    def test_health(self):
        response = self.client.get("/health")
        self.assertEqual(response.status_code, 200)
        self.assertEqual(response.json, {"status": "ok"})

    def test_prediction_uses_named_features(self):
        response = self.client.post(
            "/predict", json=dict(reversed(list(EXAMPLE.items())))
        )
        self.assertEqual(response.status_code, 200)
        self.assertEqual(response.json["species"], "setosa")
        self.assertFalse(response.json["review_required"])
        self.assertEqual(response.json["units"], "centimetres")
        self.assertEqual(response.json["schema_version"], "1.0")
        self.assertTrue(response.json["model_version"].startswith("iris-logreg-"))

    def test_units_mistake_requests_review_without_a_species(self):
        response = self.client.post(
            "/predict", json={k: v * 10 for k, v in EXAMPLE.items()}
        )
        self.assertEqual(response.status_code, 200)
        self.assertTrue(response.json["review_required"])
        self.assertIsNone(response.json["species"])

    def test_metadata_matches_served_model(self):
        metadata = self.client.get("/metadata").json
        result = self.client.post("/predict", json=EXAMPLE).json
        self.assertEqual(result["model_version"], metadata["model_version"])
        self.assertEqual(metadata["features"], list(EXAMPLE))
        self.assertEqual(metadata["training_rows"], 120)

    def test_startup_does_not_train(self):
        from unittest.mock import patch

        with patch(
            "model.fit_classifier",
            side_effect=AssertionError("Serving must not refit."),
        ):
            self.assertEqual(create_app().test_client().get("/health").status_code, 200)

    def test_checksum_and_missing_artifact_fail_clearly(self):
        import tempfile
        import shutil
        from pathlib import Path
        from model import ARTIFACTS, load_artifact

        with tempfile.TemporaryDirectory() as directory:
            with self.assertRaisesRegex(RuntimeError, "artifact is missing"):
                load_artifact(directory)
            for p in ARTIFACTS.glob("*"):
                if p.name in ["model.joblib", "metadata.json"]:
                    shutil.copyfile(p, Path(directory) / p.name)
            with (Path(directory) / "model.joblib").open("ab") as f:
                f.write(b"changed")
            with self.assertRaisesRegex(RuntimeError, "checksum"):
                load_artifact(directory)

    def test_invalid_measurements(self):
        for value in (False, "5.1", float("nan"), float("inf"), -1, 101, 10**400):
            with self.subTest(value=value):
                response = self.client.post(
                    "/predict", json={**EXAMPLE, "sepal_length_cm": value}
                )
                self.assertEqual(response.status_code, 400)
                self.assertIn("sepal_length_cm", response.json["error"])

    def test_missing_extra_or_malformed_input(self):
        examples = (
            {"sepal_length_cm": 5.1},
            {**EXAMPLE, "species": "setosa"},
            [5.1, 3.5, 1.4, 0.2],
        )
        for example in examples:
            with self.subTest(example=example):
                self.assertEqual(
                    self.client.post("/predict", json=example).status_code, 400
                )
        self.assertEqual(
            self.client.post(
                "/predict", data="{", content_type="application/json"
            ).status_code,
            400,
        )
        self.assertEqual(self.client.post("/predict", data="Flower").status_code, 415)


class ServiceTests(unittest.TestCase):
    def test_limits_and_ids(self):
        c = create_app(limit=1).test_client()
        self.assertEqual(c.get("/openapi.json").json["openapi"], "3.0.3")
        first = c.post("/predict", json=EXAMPLE)
        other = c.post("/predict", json=EXAMPLE)
        self.assertEqual(other.status_code, 429)
        self.assertNotEqual(
            first.headers["X-Request-ID"], other.headers["X-Request-ID"]
        )
        self.assertIn("handler", first.headers["Server-Timing"])
