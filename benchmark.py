"""Measure local Flask handler latency; excludes socket and network overhead."""
import json
from pathlib import Path
import statistics
import time
from app import create_app

EXAMPLE={"sepal_length_cm":5.1,"sepal_width_cm":3.5,"petal_length_cm":1.4,"petal_width_cm":.2}
def run(n=200):
    client=create_app().test_client()
    for _ in range(10):client.post("/predict",json=EXAMPLE)
    timings=[]
    for _ in range(n):
        start=time.perf_counter();response=client.post("/predict",json=EXAMPLE)
        timings.append((time.perf_counter()-start)*1000)
        assert response.status_code==200 and response.json["species"]=="setosa"
    timings.sort()
    result={"requests":n,"warmup_requests":10,"measurement":"Flask in-process test client; no network or concurrency",
            "median_ms":statistics.median(timings),"p95_ms":timings[int(.95*(n-1))],
            "model_version":client.get("/metadata").json["model_version"]}
    path=Path(__file__).resolve().parent/"artifacts/latency.json"
    path.write_text(json.dumps(result,indent=2));print(json.dumps(result,indent=2))
if __name__=="__main__":run()
