"""Serve Iris species predictions through a small Flask API."""

import math
from pathlib import Path

from flask import Flask, jsonify, request

from model import ARTIFACTS, FEATURES, load_artifact


def create_app(artifact_dir=ARTIFACTS, limit=300):
    app = Flask(__name__)
    from service import configure

    configure(app, FEATURES, limit)
    app.logger.setLevel("INFO")
    app.config["MAX_CONTENT_LENGTH"] = 4096
    bundle, metadata = load_artifact(artifact_dir)
    classifier, species = bundle["classifier"], bundle["species"]

    @app.get("/")
    def playground():
        return app.send_static_file("index.html")

    @app.get("/metadata")
    def model_metadata():
        return jsonify(metadata)

    @app.errorhandler(413)
    def too_large(error):
        return jsonify(error="Request exceeds the 4 KB limit."), 413

    @app.get("/health")
    def health():
        return jsonify(status="ok")

    @app.post("/predict")
    def predict():
        if not request.is_json:
            return jsonify(error="Use Content-Type: application/json."), 415

        payload = request.get_json(silent=True)
        if not isinstance(payload, dict) or set(payload) != set(FEATURES):
            return (
                jsonify(error="Send exactly these four measurements.", fields=FEATURES),
                400,
            )

        # Read features in the same order the model used to train.
        measurements = []
        for feature in FEATURES:
            value = payload[feature]
            try:
                number = float(value) if type(value) in (int, float) else math.nan
            except OverflowError:
                number = math.nan
            if not math.isfinite(number) or not 0 < number <= 100:
                return (
                    jsonify(
                        error=f"{feature} must be a number greater than 0 and at most 100 cm."
                    ),
                    400,
                )
            measurements.append(number)

        scaled = classifier.named_steps["standardscaler"].transform([measurements])
        distance = float(bundle["neighbors"].kneighbors(scaled)[0][0, -1])
        review = distance > bundle["support_threshold"]
        probabilities = classifier.predict_proba([measurements])[0]
        prediction = int(probabilities.argmax())
        return jsonify(
            species=None if review else str(species[prediction]),
            review_required=review,
            reason=(
                "Measurements are far from training support. Check centimetres versus millimetres."
                if review
                else "Within the recorded training support threshold."
            ),
            model_version=metadata["model_version"],
            schema_version=metadata["schema_version"],
            units="centimetres",
            confidence=None if review else float(probabilities[prediction]),
            support_distance=distance,
            support_threshold=bundle["support_threshold"],
        )

    return app
