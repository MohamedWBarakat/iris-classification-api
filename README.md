# Iris classification API

Enter millimetres where the classifier expects centimetres and see why the API withholds the prediction. The browser demo runs the exported scaler, classifier and neighbour check locally. Run Flask below to test the HTTP endpoints.

[**Test the classifier**](https://dw733.github.io/applied-data-science-portfolio/iris.html) · [Download HTML](https://github.com/dw733/iris-classification-api/raw/refs/heads/main/explore.html)

![Iris classification API interactive preview](preview.png)

Open [Swagger UI](http://127.0.0.1:8000/docs) when the server is running. Its interface loads from a CDN. The specification is available offline at `/openapi.json`. The service logs request IDs, response codes and handler duration. A per-process limit allows 300 prediction requests per client IP in a rolling minute.

Run `python load_check.py` for the [eight-worker test and measurement stress cases](load.json). All 160 in-process requests returned the expected species with distinct IDs. This excludes network time.

[![Project checks](https://github.com/dw733/iris-classification-api/actions/workflows/tests.yml/badge.svg)](https://github.com/dw733/iris-classification-api/actions/workflows/tests.yml)

A prediction is useful only when its input contract is clear. This service explores what happens before and after a small classifier answers: input validation, a frozen model version, a separate training-support check and an inspectable response.

The request playground includes a valid example, a 10× units mistake, a missing field and a Boolean measurement. Inputs outside the training-support boundary are flagged for a person before use, and species predictions are withheld. This describes a routing policy; it does not claim that a person has already reviewed the flagged inputs.

## Run locally

Use Python 3.12 in an activated virtual environment.

```bash
python -m pip install -r requirements.txt
python model.py
python -m unittest -v
python -m flask --app app:create_app run --host 127.0.0.1 --port 8000
```

Open http://127.0.0.1:8000. Training is a separate command; starting the API never calls fit. The repository includes a trained artifact and matching metadata. Rebuild after changing dependencies or training settings.

## What is checked

- Exactly four named, positive numeric measurements in centimetres. Strings, booleans, infinities, missing fields and extra fields are rejected.
- The artifact checksum, feature order, schema version and scikit-learn version are verified before serving.
- Fifth-neighbour distance is computed in the training scaler's feature space. Its threshold comes from training leave-one-out distances.
- A prediction response identifies the model and schema version. Confidence is an uncalibrated probability, separate from the support rule.

The fixed stratified test has 30 records. Logistic regression classifies 28 correctly (93.3%). The support check flags 0/30 ordinary held-out inputs and 30/30 inputs in the deliberate 10× units stress. This is one specific stress experiment, not evidence of general unfamiliar-input detection.

[Model metadata](artifacts/metadata.json) · [Input and API tests](test_api.py) · [Recorded local handler latency](artifacts/latency.json)

## Reproduce the latency check

```bash
python benchmark.py
```

The benchmark warms the service, then times 200 in-process Flask requests. It excludes sockets, network delay and concurrency. Browser latency is shown separately in the playground.

## Docker

```bash
docker build -t iris-api .
docker run --rm -p 127.0.0.1:8000:8000 iris-api
```

The image trains during the build and serves the saved artifact as a non-root user. Health is at /health, metadata at /metadata and inference at /predict.

## Why this project

This is a small flower benchmark used to practise reliable inference engineering. The useful parts transfer to other data products: explicit units, stable contracts, versioned outputs and useful failure states. The dataset's size limits performance conclusions.

[Code walkthrough](docs/INTERVIEW_GUIDE.md).

[Verification record](docs/VERIFICATION.md)

Independent project. AI assistance used for development and documentation.
