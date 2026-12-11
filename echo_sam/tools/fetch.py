"""Parallel ranged downloader via curl.exe (works around slow GitHub release assets).

Each chunk is fetched by its own curl process, so throughput scales with connection count
instead of being pinned to one slow connection.

Usage:
    python fetch.py URL OUT [--chunks 8] [--mirror https://ghfast.top/]
"""

from __future__ import annotations

import argparse
import concurrent.futures as cf
import os
import shutil
import subprocess
import sys
import time


def curl(args: list[str]) -> int:
    # NOTE: no pipes here - capturing child stdio is unreliable under the harness sandbox.
    return subprocess.run(
        ["curl.exe", *args], stdout=subprocess.DEVNULL, stderr=subprocess.DEVNULL
    ).returncode


def head_size(url: str) -> int:
    p = subprocess.run(["curl.exe", "-sIL", "--max-time", "60", url], capture_output=True, text=True)
    sizes = [int(l.split(":", 1)[1].strip()) for l in p.stdout.splitlines()
             if l.lower().startswith("content-length:") and l.split(":", 1)[1].strip().isdigit()]
    if not sizes:
        raise RuntimeError(f"no content-length for {url}")
    return max(sizes)


def fetch_range(url: str, start: int, end: int, path: str, tries: int = 6) -> bool:
    need = end - start + 1
    for attempt in range(1, tries + 1):
        rc = curl(["-s", "-L", "-r", f"{start}-{end}", "--max-time", "900", "-o", path, url])
        if rc == 0 and os.path.exists(path) and os.path.getsize(path) == need:
            return True
        time.sleep(1.5 * attempt)
    return False


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("url")
    ap.add_argument("out")
    ap.add_argument("--chunks", type=int, default=8)
    ap.add_argument("--mirror", default="https://ghfast.top/")
    args = ap.parse_args()

    full = args.mirror + args.url if args.url.startswith("http") else args.url
    total = head_size(full)
    print(f"total {total / 1048576:.1f} MB -> {args.out} in {args.chunks} chunks", flush=True)

    part_dir = args.out + ".parts"
    shutil.rmtree(part_dir, ignore_errors=True)
    os.makedirs(part_dir, exist_ok=True)
    os.makedirs(os.path.dirname(args.out) or ".", exist_ok=True)

    size = (total + args.chunks - 1) // args.chunks
    jobs = []
    for i in range(args.chunks):
        s = i * size
        e = min(s + size - 1, total - 1)
        if s > e:
            continue
        jobs.append((s, e, os.path.join(part_dir, f"p{i:02d}.bin")))

    t0 = time.time()
    with cf.ThreadPoolExecutor(max_workers=len(jobs)) as pool:
        futures = {pool.submit(fetch_range, full, s, e, p): (s, e, p) for s, e, p in jobs}
        for f in cf.as_completed(futures):
            if not f.result():
                raise RuntimeError(f"chunk failed: {futures[f]}")
    dt = time.time() - t0
    print(f"downloaded in {dt:.1f}s ({total / 1024 / dt:.0f} KB/s aggregate)", flush=True)

    with open(args.out, "wb") as out:
        for _, _, p in jobs:
            with open(p, "rb") as f:
                shutil.copyfileobj(f, out, 1 << 22)
    got = os.path.getsize(args.out)
    shutil.rmtree(part_dir, ignore_errors=True)
    if got != total:
        raise RuntimeError(f"size mismatch {got} != {total}")
    print(f"OK {args.out} {got / 1048576:.1f} MB", flush=True)
    return 0


if __name__ == "__main__":
    sys.exit(main())
