import os

import serving_metrics

serving_metrics.install() 

import mlflow.pyfunc
import uvicorn 
from mlflow.pyfunc import scoring_server 

MODEL_DIR = os.getenv("MODEL_METRICS_MODEL_DIR", "/opt/ml/model")
HOST = os.getenv("SERVING_HOST", "0.0.0.0")
PORT = int(os.getenv("SERVING_PORT", "8080"))


def main():
    print(f"[serve] memuat model dari {MODEL_DIR}", flush=True)
    app = scoring_server.init(mlflow.pyfunc.load_model(MODEL_DIR))
    interface = "wsgi" if hasattr(app, "wsgi_app") else "asgi3"
    print(f"[serve] scoring server MLflow ({interface}) di http://{HOST}:{PORT}, 1 worker", flush=True)
    uvicorn.run(app, host=HOST, port=PORT, workers=1, interface=interface, log_level="info")


if __name__ == "__main__":
    main()