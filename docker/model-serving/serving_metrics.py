import glob
import importlib.abc
import io
import json
import os
import socket
import sys
import time

TARGET_MODULE = "mlflow.pyfunc.scoring_server"
MODEL_DIR = os.getenv("MODEL_METRICS_MODEL_DIR", "/opt/ml/model")
KNOWN_ENDPOINTS = {"/invocations", "/ping", "/health", "/version"}
MONITORED_FEATURES = ["video_age_hours", "view_count_log", "appearances_so_far", "view_growth_per_hour"]

_metrics = None
_model = None
_model_failed = False


def _log(msg):
    print(f"[serving-metrics] {msg}", file=sys.stderr, flush=True)


def _init_metrics(server):
    global _metrics
    if _metrics is not None:
        return _metrics
    from prometheus_client import Counter, Gauge, Histogram, Summary

    m = {
        "requests": Counter("model_requests_total", "Jumlah request ke scoring server",
                            ["endpoint", "status"]),
        "latency": Histogram("model_request_latency_seconds", "Latensi request (detik)", ["endpoint"],
                             buckets=(0.005, 0.01, 0.025, 0.05, 0.1, 0.25, 0.5, 1.0, 2.5, 5.0)),
        "rows": Counter("model_inference_rows_total", "Jumlah baris (video) yang diprediksi"),
        "proba": Histogram("model_prediction_probability",
                           "Probabilitas kelas 1 (video bertahan 24 jam) per baris",
                           buckets=tuple(round(0.1 * i, 1) for i in range(1, 11))),
        "classes": Counter("model_predictions_total", "Jumlah prediksi per kelas", ["predicted_class"]),
        "feature": Summary("model_input_feature", "Nilai fitur input per baris", ["feature"]),
        "info": Gauge("model_serving_info", "Identitas replika scoring server",
                      ["replica", "server", "mlflow_version"]),
    }
    try:
        import mlflow
        version = mlflow.__version__
    except Exception:
        version = "unknown"
    m["info"].labels(replica=socket.gethostname(), server=server, mlflow_version=version).set(1)
    _metrics = m
    return m


def _load_model():
    """Model sklearn yang sama dengan yang dilayani, untuk menghitung probabilitas."""
    global _model, _model_failed
    if _model is not None or _model_failed:
        return _model
    try:
        import cloudpickle
        path = os.path.join(MODEL_DIR, "model.pkl")
        if not os.path.exists(path):
            path = sorted(glob.glob(os.path.join(MODEL_DIR, "*.pkl")))[0]
        with open(path, "rb") as f:
            _model = cloudpickle.load(f)
        _log(f"model untuk metrik probabilitas dimuat dari {path}")
    except Exception as e:
        _model_failed = True
        _log(f"metrik probabilitas dinonaktifkan: {type(e).__name__}: {e}")
    return _model


def _endpoint(path):
    return path if path in KNOWN_ENDPOINTS else "other"


def _to_frame(payload):
    import pandas as pd

    if "dataframe_split" in payload:
        d = payload["dataframe_split"]
        return pd.DataFrame(d["data"], columns=d.get("columns"))
    if "dataframe_records" in payload:
        return pd.DataFrame(payload["dataframe_records"])
    return None


def _analyze(m, body, resp_body):
    try:
        df = _to_frame(json.loads(body or b"{}"))
        if df is None or df.empty:
            return
        m["rows"].inc(len(df))
        for f in MONITORED_FEATURES:
            if f in df.columns:
                for v in df[f].astype(float):
                    m["feature"].labels(feature=f).observe(v)
        model = _load_model()
        if model is not None:
            cols = list(getattr(model, "feature_names_in_", df.columns))
            for p in model.predict_proba(df[cols])[:, 1]:
                m["proba"].observe(float(p))
        preds = json.loads(resp_body or b"{}").get("predictions", [])
        for p in preds:
            m["classes"].labels(predicted_class=str(int(p)) if isinstance(p, (int, float)) else str(p)).inc()
    except Exception as e:  # instrumentasi tidak boleh mengganggu serving
        _log(f"analisis request dilewati: {type(e).__name__}: {e}")


def _record(m, endpoint, status, elapsed, body=b"", resp_body=b""):
    m["requests"].labels(endpoint=endpoint, status=status).inc()
    m["latency"].labels(endpoint=endpoint).observe(elapsed)
    if endpoint == "/invocations" and status.startswith("2"):
        _analyze(m, body, resp_body)


class WSGIMetrics:
    """Middleware untuk Flask (MLflow 2.x, gunicorn)."""

    def __init__(self, app):
        self.app = app
        self.m = _init_metrics("flask-gunicorn")

    def __call__(self, environ, start_response):
        from prometheus_client import CONTENT_TYPE_LATEST, generate_latest

        path = environ.get("PATH_INFO", "")
        if path == "/metrics":
            data = generate_latest()
            start_response("200 OK", [("Content-Type", CONTENT_TYPE_LATEST),
                                      ("Content-Length", str(len(data)))])
            return [data]

        endpoint = _endpoint(path)
        body = b""
        if endpoint == "/invocations":
            length = int(environ.get("CONTENT_LENGTH") or 0)
            body = environ["wsgi.input"].read(length) if length else environ["wsgi.input"].read()
            environ["wsgi.input"] = io.BytesIO(body)
            environ["CONTENT_LENGTH"] = str(len(body))

        status = {"code": "500"}

        def _start_response(s, headers, exc_info=None):
            status["code"] = s.split(" ", 1)[0]
            return start_response(s, headers, exc_info) if exc_info else start_response(s, headers)

        t0 = time.perf_counter()
        try:
            result = self.app(environ, _start_response)
            try:
                chunks = list(result)
            finally:
                if hasattr(result, "close"):
                    result.close()
        except Exception:
            _record(self.m, endpoint, "500", time.perf_counter() - t0)
            raise
        _record(self.m, endpoint, status["code"], time.perf_counter() - t0, body, b"".join(chunks))
        return chunks


class ASGIMetrics:
    """Middleware untuk FastAPI (MLflow 3.x, uvicorn)."""

    def __init__(self, app):
        self.app = app
        self.m = _init_metrics("fastapi-uvicorn")

    def __getattr__(self, name):  # tetap terlihat seperti aplikasi aslinya
        return getattr(self.app, name)

    async def __call__(self, scope, receive, send):
        if scope["type"] != "http":
            return await self.app(scope, receive, send)
        from prometheus_client import CONTENT_TYPE_LATEST, generate_latest

        path = scope.get("path", "")
        if path == "/metrics":
            data = generate_latest()
            await send({"type": "http.response.start", "status": 200,
                        "headers": [(b"content-type", CONTENT_TYPE_LATEST.encode())]})
            await send({"type": "http.response.body", "body": data})
            return

        endpoint = _endpoint(path)
        body = b""
        recv = receive
        if endpoint == "/invocations":
            parts, more = [], True
            while more:
                msg = await receive()
                if msg["type"] != "http.request":
                    break
                parts.append(msg.get("body", b""))
                more = msg.get("more_body", False)
            body = b"".join(parts)
            replayed = False

            async def recv():
                nonlocal replayed
                if not replayed:
                    replayed = True
                    return {"type": "http.request", "body": body, "more_body": False}
                return await receive()

        status = {"code": "500"}
        resp_parts = []

        async def _send(msg):
            if msg["type"] == "http.response.start":
                status["code"] = str(msg["status"])
            elif msg["type"] == "http.response.body" and endpoint == "/invocations":
                resp_parts.append(msg.get("body", b""))
            await send(msg)

        t0 = time.perf_counter()
        try:
            await self.app(scope, recv, _send)
        finally:
            _record(self.m, endpoint, status["code"], time.perf_counter() - t0, body, b"".join(resp_parts))


def _wrap_app(app):
    if hasattr(app, "wsgi_app"):  # Flask
        app.wsgi_app = WSGIMetrics(app.wsgi_app)
        _log("endpoint /metrics aktif (Flask/gunicorn)")
        return app
    _log("endpoint /metrics aktif (ASGI/uvicorn)")
    return ASGIMetrics(app)


def _patch(module):
    if getattr(module, "_metrics_patched", False):
        return
    original_init = module.init

    def init(*args, **kwargs):
        return _wrap_app(original_init(*args, **kwargs))

    module.init = init
    module._metrics_patched = True


class _ScoringServerFinder(importlib.abc.MetaPathFinder):
    """Membungkus scoring_server.init segera setelah modulnya di-import."""

    def find_spec(self, name, path, target=None):
        if name != TARGET_MODULE:
            return None
        for finder in sys.meta_path:
            if finder is self or not hasattr(finder, "find_spec"):
                continue
            spec = finder.find_spec(name, path, target)
            if spec is None or spec.loader is None:
                continue
            original_exec = spec.loader.exec_module

            def exec_module(module, _orig=original_exec):
                _orig(module)
                _patch(module)

            spec.loader.exec_module = exec_module
            return spec
        return None


def install():
    if TARGET_MODULE in sys.modules:
        _patch(sys.modules[TARGET_MODULE])
    elif not any(isinstance(f, _ScoringServerFinder) for f in sys.meta_path):
        sys.meta_path.insert(0, _ScoringServerFinder())
