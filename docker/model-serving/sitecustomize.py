import os

if os.environ.get("MODEL_METRICS_ENABLED") == "1":
    try:
        import serving_metrics

        serving_metrics.install()
    except Exception as e:  # jangan pernah menggagalkan proses Python
        print(f"[serving-metrics] instrumentasi tidak aktif: {e}", flush=True)
