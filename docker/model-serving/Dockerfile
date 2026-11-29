FROM youtube-trending-mlflow-serve:latest

RUN set -e; \
    if command -v python >/dev/null 2>&1; then PY=python; else PY=python3; fi; \
    echo "Python untuk instalasi: $(command -v $PY)"; \
    $PY -m pip install --no-cache-dir --target /opt/metrics/site prometheus-client==0.21.1

COPY sitecustomize.py serving_metrics.py serve.py /opt/metrics/site/

ENV PYTHONPATH=/opt/metrics/site \
    MODEL_METRICS_ENABLED=1 \
    MODEL_METRICS_MODEL_DIR=/opt/ml/model \
    SERVING_HOST=0.0.0.0 \
    SERVING_PORT=8080

EXPOSE 8080

ENTRYPOINT ["python", "/opt/metrics/site/serve.py"]