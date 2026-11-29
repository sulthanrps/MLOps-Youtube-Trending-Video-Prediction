"""
traffic_generator.py - Membangkitkan trafik prediksi ke load balancer model-serving (LK-11).

Berbeda dengan load_test.py (payload yang sama berulang), skrip ini mengirim baris video asli
yang diacak dari snapshot terbaru di data/processed/, sehingga distribusi fitur dan skor
prediksi di Grafana terlihat realistis.

Mode:
  normal : baris asli apa adanya
  drift  : fitur digeser untuk mensimulasikan perubahan pola trending
           (video lebih tua, sudah lama di trending, pertumbuhan views melambat)

Pemakaian (dari root repo, stack Docker Compose berjalan):
  python scripts/traffic_generator.py --mode normal --duration 600 --rps 15
  python scripts/traffic_generator.py --mode drift  --duration 300 --rps 15
"""

import argparse
import json
import random
import sys
import threading
import time
from collections import Counter
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

import requests
import yaml

ROOT = Path(__file__).resolve().parents[1]
INT_FEATURES = {"is_first_appearance", "appearances_so_far", "category_id",
                "publish_hour_wib", "publish_dayofweek"}


def load_pool(n_snapshots):
    features = yaml.safe_load((ROOT / "models/production/model_metadata.yaml").read_text())["features"]
    try:
        sys.path.insert(0, str(ROOT / "src" / "models"))
        import train as T

        df = T.add_features(T.load_data())
        recent = sorted(df["snapshot_timestamp"].unique())[-n_snapshots:]
        rows = df[df["snapshot_timestamp"].isin(recent)][features].to_dict("records")
        print(f"[POOL] {len(rows)} baris dari {len(recent)} snapshot terakhir di data/processed")
    except Exception as e:
        sample = json.loads((ROOT / "sample_serving_request.json").read_text())["dataframe_split"]
        rows = [dict(zip(sample["columns"], r)) for r in sample["data"]]
        print(f"[POOL] data/processed tidak tersedia ({type(e).__name__}); memakai {len(rows)} baris "
              f"sample_serving_request.json")
    return features, rows


def apply_drift(row, strength):
    r = dict(row)
    r["video_age_hours"] = r["video_age_hours"] * (1 + 2 * strength) + 24 * strength
    r["hours_since_first_seen"] = r["hours_since_first_seen"] + 36 * strength
    r["appearances_so_far"] = r["appearances_so_far"] + round(5 * strength)
    for g in ("view_growth_per_hour", "like_growth_per_hour", "comment_growth_per_hour"):
        r[g] = r[g] * (1 - 0.8 * strength)
    r["views_per_hour_lifetime"] = r["views_per_hour_lifetime"] * (1 - 0.5 * strength)
    r["is_first_appearance"] = 0
    return r


def to_payload(features, rows):
    data = [[int(r[c]) if c in INT_FEATURES else float(r[c]) for c in features] for r in rows]
    return json.dumps({"dataframe_split": {"columns": features, "data": data}})


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--url", default="http://localhost:8090/invocations")
    ap.add_argument("--mode", choices=["normal", "drift"], default="normal")
    ap.add_argument("--drift-strength", type=float, default=1.0, help="0 sampai 1")
    ap.add_argument("--duration", type=int, default=300, help="detik")
    ap.add_argument("--rps", type=float, default=15, help="target request per detik")
    ap.add_argument("--batch", type=int, default=5, help="maksimum video per request")
    ap.add_argument("--concurrency", type=int, default=16)
    ap.add_argument("--snapshots", type=int, default=12)
    a = ap.parse_args()

    features, pool = load_pool(a.snapshots)
    session = requests.Session()
    stats = Counter()
    lock = threading.Lock()

    def send():
        rows = random.sample(pool, k=min(len(pool), random.randint(1, a.batch)))
        if a.mode == "drift":
            rows = [apply_drift(r, a.drift_strength) for r in rows]
        try:
            r = session.post(a.url, data=to_payload(features, rows),
                             headers={"Content-Type": "application/json"}, timeout=30)
            key = f"HTTP {r.status_code}"
            if r.ok:
                preds = r.json().get("predictions", [])
                with lock:
                    stats["pred_1"] += sum(1 for p in preds if int(p) == 1)
                    stats["pred_total"] += len(preds)
        except requests.RequestException as e:
            key = type(e).__name__
        with lock:
            stats[key] += 1

    print(f"[RUN] mode={a.mode} durasi={a.duration}s target={a.rps} req/s -> {a.url}")
    start = last = time.time()
    interval = 1.0 / a.rps
    with ThreadPoolExecutor(max_workers=a.concurrency) as ex:
        next_t = start
        while time.time() - start < a.duration:
            ex.submit(send)
            next_t += interval
            time.sleep(max(0.0, next_t - time.time()))
            if time.time() - last >= 10:
                last = time.time()
                with lock:
                    rate = stats["pred_1"] / max(1, stats["pred_total"])
                    codes = {k: v for k, v in stats.items() if not k.startswith("pred")}
                print(f"  t={int(last - start):>4}s  {codes}  proporsi 'bertahan'={rate:.1%}")
    rate = stats["pred_1"] / max(1, stats["pred_total"])
    codes = {k: v for k, v in stats.items() if not k.startswith("pred")}
    print(f"[SELESAI] {codes} | {stats['pred_total']} video diprediksi | proporsi 'bertahan' {rate:.1%}")


if __name__ == "__main__":
    main()
