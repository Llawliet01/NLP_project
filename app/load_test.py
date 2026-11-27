"""Simple load test: send val messages to a running API with N concurrent clients.

Run:  python -m app.load_test --url http://localhost:8000 --n 500 --concurrency 8
Reports client-side throughput and latency, plus the server's /stats (fast-path share, p50/p95).
"""
import argparse
import asyncio
import time

import httpx
import numpy as np
import pandas as pd

from src.config import load_config, path


async def run(url: str, texts: list[str], concurrency: int) -> list[float]:
    queue = asyncio.Queue()
    for t in texts:
        queue.put_nowait(t)
    latencies, errors = [], [0]

    async def worker(client):
        while not queue.empty():
            text = queue.get_nowait()
            start = time.perf_counter()
            r = await client.post(f"{url}/classify", json={"text": text[:1000]})
            if r.status_code == 200:
                latencies.append((time.perf_counter() - start) * 1000)
            else:
                errors[0] += 1

    async with httpx.AsyncClient(timeout=60) as client:
        await asyncio.gather(*[worker(client) for _ in range(concurrency)])
    if errors[0]:
        print("errors:", errors[0])
    return latencies


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--url", default="http://localhost:8000")
    ap.add_argument("--n", type=int, default=500)
    ap.add_argument("--concurrency", type=int, default=8)
    args = ap.parse_args()
    cfg = load_config()
    val = pd.read_csv(path(cfg, "splits_dir") / "val.csv", keep_default_na=False)
    texts = val["text"].sample(args.n, random_state=cfg["seed"]).tolist()
    start = time.perf_counter()
    lat = asyncio.run(run(args.url, texts, args.concurrency))
    wall = time.perf_counter() - start
    print(f"{len(lat)} requests, concurrency {args.concurrency}: {len(lat) / wall:.1f} req/s, "
          f"client p50 {np.percentile(lat, 50):.1f} ms, p95 {np.percentile(lat, 95):.1f} ms")
    print("server /stats:", httpx.get(f"{args.url}/stats").json())


if __name__ == "__main__":
    main()
