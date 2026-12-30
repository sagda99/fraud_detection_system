"""Replays historical transactions against the API as a continuous stream.

    python -m simulator.transaction_generator --rate 5 --limit 500
    python -m simulator.transaction_generator --rate 20 --loop          # runs until Ctrl-C

By default it streams the chronological TEST split (the part the model never trained on).
The label (`Class`) is held back locally; it is sent to /labels only AFTER the prediction is stored,
so live precision/recall can be measured without ever leaking the answer to the model.
"""
from __future__ import annotations

import argparse
import logging
import random
import time
from dataclasses import dataclass, field

import requests

from src import config
from src.data.preprocessing import load_raw, split_chronological

log = logging.getLogger("simulator")


@dataclass
class Stats:
    sent: int = 0
    ok: int = 0
    failed: int = 0
    duplicates: int = 0
    retries: int = 0
    fraud_flagged: int = 0
    client_latency_ms: list = field(default_factory=list)
    started: float = field(default_factory=time.perf_counter)

    def report(self) -> str:
        elapsed = max(time.perf_counter() - self.started, 1e-9)
        lat = sorted(self.client_latency_ms)
        p50 = lat[len(lat) // 2] if lat else 0
        p95 = lat[int(len(lat) * 0.95) - 1] if len(lat) > 20 else (lat[-1] if lat else 0)
        return (f"sent={self.sent} ok={self.ok} failed={self.failed} dup={self.duplicates} retries={self.retries} "
                f"flagged={self.fraud_flagged} throughput={self.ok / elapsed:.1f} tx/s "
                f"round-trip p50={p50:.1f}ms p95={p95:.1f}ms")


def post_with_retry(session: requests.Session, url: str, payload: dict, stats: Stats, retries: int = 3):
    """POST with exponential backoff on connection errors and 5xx. Returns the response or None."""
    for attempt in range(retries + 1):
        try:
            r = session.post(url, json=payload, timeout=5)
            if r.status_code < 500:
                return r
            log.warning("server error %s (attempt %d)", r.status_code, attempt + 1)
        except requests.RequestException as e:
            log.warning("request failed: %s (attempt %d)", e.__class__.__name__, attempt + 1)
        if attempt < retries:
            stats.retries += 1
            time.sleep(0.2 * 2 ** attempt)
    return None


def run(api: str, rate: float, limit: int | None, source: str, loop: bool, jitter: bool, send_labels: bool,
        id_prefix: str, seed: int) -> Stats:
    df = load_raw()
    if source == "test":
        df = split_chronological(df)[2]
    df = df.reset_index(drop=True)
    rng = random.Random(seed)
    base_prefix = id_prefix
    stats, session = Stats(), requests.Session()
    interval = 1.0 / rate if rate > 0 else 0.0
    n = 0
    log.info("streaming %d rows (%s) to %s at ~%.1f tx/s", len(df), source, api, rate)
    try:
        while True:
            for i, row in df.iterrows():
                if limit is not None and n >= limit:
                    return stats
                row = row.to_dict()
                label = int(row.pop("Class"))                        # <- held back, never sent to /predict
                tx_id = f"{id_prefix}{n:06d}"
                t0 = time.perf_counter()
                r = post_with_retry(session, f"{api}/predict", {"transaction_id": tx_id, **row}, stats)
                stats.sent += 1
                n += 1
                if r is None or r.status_code >= 400 and r.status_code != 409:
                    stats.failed += 1
                    if r is not None:
                        log.error("rejected %s: %s %s", tx_id, r.status_code, r.text[:200])
                elif r.status_code == 409:
                    stats.duplicates += 1
                else:
                    stats.ok += 1
                    stats.client_latency_ms.append((time.perf_counter() - t0) * 1000)
                    body = r.json()
                    stats.fraud_flagged += body["prediction"] == "Fraud"
                    if send_labels:
                        post_with_retry(session, f"{api}/labels", {"transaction_id": tx_id, "label": label}, stats)
                if stats.sent % 50 == 0:
                    log.info(stats.report())
                if interval:
                    time.sleep(rng.expovariate(1 / interval) if jitter else max(0, interval - (time.perf_counter() - t0)))
            if not loop:
                return stats
            id_prefix = f"{base_prefix}R{n}_"   # new ids on every pass
    except KeyboardInterrupt:
        log.info("stopped by user")
        return stats


if __name__ == "__main__":
    logging.basicConfig(level=logging.INFO, format="%(asctime)s %(levelname)s %(message)s")
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--api", default=config.API_URL)
    ap.add_argument("--rate", type=float, default=5.0, help="average transactions per second (0 = as fast as possible)")
    ap.add_argument("--limit", type=int, default=None, help="stop after N transactions")
    ap.add_argument("--source", choices=["test", "all"], default="test")
    ap.add_argument("--loop", action="store_true", help="restart from the beginning when the data runs out")
    ap.add_argument("--no-jitter", action="store_true", help="fixed intervals instead of random (Poisson) arrivals")
    ap.add_argument("--no-labels", action="store_true", help="do not report ground-truth labels to /labels")
    ap.add_argument("--id-prefix", default="TX")
    ap.add_argument("--seed", type=int, default=7)
    a = ap.parse_args()
    s = run(a.api, a.rate, a.limit, a.source, a.loop, not a.no_jitter, not a.no_labels, a.id_prefix, a.seed)
    log.info("FINAL: %s", s.report())
