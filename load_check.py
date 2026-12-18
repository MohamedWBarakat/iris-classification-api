"""Concurrent in-process requests. No network or third party calls."""

from concurrent.futures import ThreadPoolExecutor
from benchmark import EXAMPLE
from app import create_app
from time import perf_counter
from pathlib import Path
import json


def run():
    app = create_app()

    def check(i):
        with app.test_client() as c:
            start = perf_counter()
            r = c.post("/predict", json=EXAMPLE)
            assert r.status_code == 200 and r.json["species"] == "setosa"
            return (perf_counter() - start) * 1000, r.headers["X-Request-ID"]

    with ThreadPoolExecutor(max_workers=8) as pool:
        results = list(pool.map(check, range(160)))
    assert len(set(r[1] for r in results)) == 160
    cases = {}
    for label, scale in [
        ("unchanged", [1] * 4),
        ("tenfold", [10] * 4),
        ("one field tenfold", [1, 1, 10, 1]),
        ("small change", [1, 1.05, 1, 1]),
        ("mixed proportions", [1, 0.2, 3, 8]),
    ]:
        with app.test_client() as client:
            result = client.post(
                "/predict",
                json={
                    k: v * m for (k, v), m in zip(EXAMPLE.items(), scale, strict=True)
                },
            )
            cases[label] = result.json
    report = dict(
        workers=8,
        requests=160,
        unique_ids=160,
        p95_ms=round(sorted(results)[151][0], 3),
        cases=cases,
    )
    Path(__file__).with_name("load.json").write_text(json.dumps(report, indent=2))


if __name__ == "__main__":
    run()
