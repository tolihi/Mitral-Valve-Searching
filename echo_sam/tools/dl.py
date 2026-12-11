"""Resumable multi-mirror downloader for slow/unstable GitHub release assets.

Loops over a list of mirrors, resuming with curl -C -, and only stops when the file reaches the
expected size. Handles connection resets (which plain curl --retry gives up on).

Usage:
    python dl.py URL OUT [--mirrors a,b,c] [--expect BYTES]
"""

from __future__ import annotations

import argparse
import os
import subprocess
import sys
import time


def head_size(url: str) -> int | None:
    p = subprocess.run(["curl.exe", "-sIL", "--max-time", "40", url],
                       stdout=subprocess.PIPE, stderr=subprocess.DEVNULL, text=True)
    sizes = [int(l.split(":", 1)[1].strip()) for l in p.stdout.splitlines()
             if l.lower().startswith("content-length:") and l.split(":", 1)[1].strip().isdigit()]
    return max(sizes) if sizes else None


def size_of(path: str) -> int:
    return os.path.getsize(path) if os.path.exists(path) else 0


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("url")
    ap.add_argument("out")
    ap.add_argument("--mirrors", default="https://ghfast.top/,https://gh-proxy.com/,https://github.moeyy.xyz/,https://ghproxy.net/,https://hub.gitmirror.com/,")
    ap.add_argument("--expect", type=int, default=0)
    ap.add_argument("--rounds", type=int, default=60)
    args = ap.parse_args()

    mirrors = [m.strip() for m in args.mirrors.split(",") if m.strip()]
    mirrors.append("")  # bare URL last
    os.makedirs(os.path.dirname(args.out) or ".", exist_ok=True)

    total = args.expect or head_size("https://ghfast.top/" + args.url) or 0
    print(f"target {args.out} total={total}", flush=True)

    last = -1
    stall = 0
    t0 = time.time()
    for rnd in range(args.rounds):
        for m in mirrors:
            cur = size_of(args.out)
            if total and cur >= total:
                break
            url = (m + args.url) if m else args.url
            subprocess.run(
                ["curl.exe", "-sL", "-C", "-", "--max-time", "180", "--connect-timeout", "20",
                 "-o", args.out, url],
                stdout=subprocess.DEVNULL, stderr=subprocess.DEVNULL,
            )
            cur2 = size_of(args.out)
            print(f"  round {rnd} mirror {m or 'direct'}: {cur2 / 1048576:.2f} MB "
                  f"(+{(cur2 - cur) / 1024:.0f} KB, {(cur2 / 1024) / max(1e-9, time.time() - t0):.0f} KB/s avg)", flush=True)
            if total and cur2 >= total:
                break
            if cur2 == cur:
                stall += 1
            else:
                stall = 0
        if total and size_of(args.out) >= total:
            break
        if stall >= len(mirrors) * 3:
            print("  no progress across all mirrors, giving up", flush=True)
            break
        time.sleep(1)

    got = size_of(args.out)
    ok = (not total) or got == total
    print(f"{'OK' if ok else 'INCOMPLETE'} {args.out} {got / 1048576:.1f} MB of {total / 1048576:.1f} MB "
          f"in {time.time() - t0:.0f}s", flush=True)
    return 0 if ok else 1


if __name__ == "__main__":
    sys.exit(main())
