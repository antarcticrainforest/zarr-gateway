"""Replay a gridlook-like request pattern against a zarr-gateway dataset and
report server latency per chunk.

gridlook first reads the metadata, then all chunks of the coordinate
arrays, then all chunks of one time step at a time, over at most six
connections (HTTP/1.1 in a browser). We do the same and measure, per
request, the time to the first byte (server work) and the total time.

Usage:
  python replay.py URL [--steps 4] [--connections 6] [--json]

URL is a dataset's Zarr URL as printed by the portal, e.g.
http://127.0.0.1:8321/z/<token>/browser/home/me/data/tas.zarr
"""

from __future__ import annotations

import argparse
import http.client
import json
import statistics
import threading
import time
from concurrent.futures import ThreadPoolExecutor
from itertools import product
from urllib.parse import urlsplit

_local = threading.local()


def _conn(host: str, port: int) -> http.client.HTTPConnection:
    c = getattr(_local, "conn", None)
    if c is None:
        c = _local.conn = http.client.HTTPConnection(host, port, timeout=120)
    return c


def fetch(host, port, path):
    conn = _conn(host, port)
    t0 = time.perf_counter()
    conn.request("GET", path)
    resp = conn.getresponse()
    ttfb = time.perf_counter() - t0
    body = resp.read()
    total = time.perf_counter() - t0
    return resp.status, len(body), ttfb, total, body


def chunk_keys(meta: dict, name: str, lead_index: int | None):
    zarray = meta["metadata"][f"{name}/.zarray"]
    grid = [(-(-s // c)) if c else 0 for s, c in zip(zarray["shape"], zarray["chunks"])]
    if not grid:
        return [f"{name}/0"]
    ranges = [range(n) for n in grid]
    if lead_index is not None:
        ranges[0] = range(lead_index, lead_index + 1)
    return [f"{name}/" + ".".join(map(str, idx)) for idx in product(*ranges)]


def stats(values):
    values = sorted(values)
    if not values:
        return {}
    return {
        "n": len(values),
        "median_ms": round(1000 * statistics.median(values), 2),
        "p95_ms": round(1000 * values[min(len(values) - 1, int(0.95 * len(values)))], 2),
        "max_ms": round(1000 * values[-1], 2),
    }


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("url")
    ap.add_argument("--steps", type=int, default=4, help="time steps to step through")
    ap.add_argument("--connections", type=int, default=6)
    ap.add_argument("--json", action="store_true")
    args = ap.parse_args()

    parts = urlsplit(args.url.rstrip("/"))
    host, port, base = parts.hostname, parts.port or 80, parts.path

    t0 = time.perf_counter()
    status, _, ttfb, total, body = fetch(host, port, base + "/.zmetadata")
    assert status == 200, f".zmetadata: HTTP {status}"
    meta = json.loads(body)
    first_metadata = total

    arrays = {k.rsplit("/", 1)[0]: v for k, v in meta["metadata"].items() if k.endswith("/.zarray")}
    attrs = {k.rsplit("/", 1)[0]: v for k, v in meta["metadata"].items() if k.endswith("/.zattrs")}
    dims = {name: attrs[name].get("_ARRAY_DIMENSIONS", []) for name in arrays}
    coords = [n for n in arrays if len(dims[n]) <= 1]
    data = [n for n in arrays if len(dims[n]) >= 2]
    # The data variable with the most elements, as a viewer would show.
    target = max(data, key=lambda n: len(arrays[n]["shape"]) * 10**12 + int(
        __import__("math").prod(arrays[n]["shape"])))
    has_time = len(arrays[target]["shape"]) >= 3 or (dims[target] and dims[target][0] == "time")

    results = {"coordinates": [], "steps": []}
    sizes = []
    with ThreadPoolExecutor(args.connections) as pool:
        def run(keys):
            start = time.perf_counter()
            out = list(pool.map(lambda k: fetch(host, port, f"{base}/{k}"), keys))
            return time.perf_counter() - start, out

        keys = [k for n in coords for k in chunk_keys(meta, n, None)]
        wall, out = run(keys)
        results["coordinates"].append((wall, out))
        n_steps = arrays[target]["shape"][0] if has_time else 1
        for step in range(min(args.steps, n_steps)):
            keys = chunk_keys(meta, target, step if has_time else None)
            wall, out = run(keys)
            results["steps"].append((wall, out))

    chunk_ttfb = [r[2] for _, out in results["steps"] for r in out if r[0] == 200]
    chunk_total = [r[3] for _, out in results["steps"] for r in out if r[0] == 200]
    sizes = [r[1] for _, out in results["steps"] for r in out if r[0] == 200]
    report = {
        "dataset": args.url,
        "array": target,
        "chunk_shape": arrays[target]["chunks"],
        "first_metadata_ms": round(1000 * first_metadata, 2),
        "coordinate_requests": len(results["coordinates"][0][1]),
        "coordinates_wall_ms": round(1000 * results["coordinates"][0][0], 2),
        "steps": len(results["steps"]),
        "chunks_per_step": len(results["steps"][0][1]) if results["steps"] else 0,
        "step_wall_ms": [round(1000 * w, 2) for w, _ in results["steps"]],
        "chunk_ttfb": stats(chunk_ttfb),
        "chunk_total": stats(chunk_total),
        "mean_chunk_bytes": int(statistics.mean(sizes)) if sizes else 0,
        "total_wall_ms": round(1000 * (time.perf_counter() - t0), 2),
    }
    if args.json:
        print(json.dumps(report, indent=2))
        return
    print(f"dataset:            {report['dataset']}")
    print(f"array:              {target} chunks {report['chunk_shape']}, "
          f"{report['chunks_per_step']} chunk(s) per step, ~{report['mean_chunk_bytes']} bytes each")
    print(f"first .zmetadata:   {report['first_metadata_ms']} ms (includes opening the file)")
    print(f"coordinates:        {report['coordinate_requests']} requests in {report['coordinates_wall_ms']} ms")
    print(f"per step (wall):    {report['step_wall_ms']} ms")
    t = report["chunk_ttfb"]
    print(f"chunk server time:  median {t['median_ms']} ms, p95 {t['p95_ms']} ms, max {t['max_ms']} ms "
          f"(n={t['n']})")
    print(f"total:              {report['total_wall_ms']} ms")


if __name__ == "__main__":
    main()
