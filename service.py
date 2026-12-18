"""Per-process request controls for a small local service."""

from flask import request, g, jsonify
from collections import deque, OrderedDict
from threading import Lock
import uuid, json, time


def configure(app, features, limit):
    windows = OrderedDict()
    lock = Lock()

    @app.before_request
    def begin():
        g.request_id = uuid.uuid4().hex
        g.start = time.monotonic()
        if request.path == "/predict" and request.method == "POST":
            with lock:
                key = request.remote_addr
                times = windows.setdefault(key, deque())
                windows.move_to_end(key)
                if len(windows) > 4096:
                    windows.popitem(last=False)
                while times and times[0] <= g.start - 60:
                    times.popleft()
                if len(times) >= limit:
                    return (
                        jsonify(error="Request limit reached."),
                        429,
                        {"Retry-After": "60"},
                    )
                times.append(g.start)

    @app.after_request
    def finish(response):
        elapsed = round(1000 * (time.monotonic() - g.start), 3)
        response.headers["X-Request-ID"] = g.request_id
        response.headers["Server-Timing"] = f"handler;dur={elapsed}"
        app.logger.info(
            json.dumps(
                dict(
                    request_id=g.request_id,
                    route=request.url_rule.rule if request.url_rule else "unmatched",
                    method=request.method,
                    status=response.status_code,
                    ms=elapsed,
                )
            )
        )
        return response

    @app.get("/openapi.json")
    def spec():
        fields = {
            k: dict(type="number", minimum=0, exclusiveMinimum=True, maximum=100)
            for k in features
        }
        schema = dict(
            type="object",
            required=list(features),
            properties=fields,
            additionalProperties=False,
            example=dict(zip(features, [5.1, 3.5, 1.4, 0.2])),
        )
        body = {"required": True, "content": {"application/json": {"schema": schema}}}
        paths = {
            "/predict": {
                "post": {
                    "summary": "Predict from centimetres or flag an unfamiliar input",
                    "requestBody": body,
                    "responses": {
                        s: {"description": d}
                        for s, d in [
                            ("200", "Prediction or review flag"),
                            ("400", "Invalid values"),
                            ("413", "Body over 4 KB"),
                            ("415", "Expected JSON"),
                            ("429", "Rate limited"),
                        ]
                    },
                }
            }
        }
        for name in ["health", "metadata"]:
            paths["/" + name] = {"get": {"responses": {"200": {"description": name}}}}
        return jsonify(
            openapi="3.0.3",
            info=dict(title="Iris inference", version="1.0"),
            paths=paths,
        )

    @app.get("/docs")
    def docs():
        return """<!doctype html><title>Iris API</title><link rel="stylesheet" href="https://cdn.jsdelivr.net/npm/swagger-ui-dist@5.17.14/swagger-ui.css">
        <div id="swagger"></div><script src="https://cdn.jsdelivr.net/npm/swagger-ui-dist@5.17.14/swagger-ui-bundle.js"></script>
        <script>SwaggerUIBundle({url:"/openapi.json",dom_id:"#swagger",validatorUrl:null})</script>"""
