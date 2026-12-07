"""Keep the WSL VM's page cache from ballooning into Windows host memory.

Windows logged a low-virtual-memory condition with vmmemWSL at 26.3GB
just before the 2026-09-24 16:43 VM teardown (the 4th that day): Linux
reported ~8GB 'available', but reads of the multi-GB feature caches sit in
page cache that the VM keeps committed on the host. No passwordless sudo,
so instead of drop_caches this uses posix_fadvise(DONTNEED) -- allowed
for any readable file -- on every large project data file, every 30s.

Run detached: setsid nohup .venv/bin/python scripts/evict_page_cache.py &
"""
import os
import time
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
MIN_BYTES = 20 * 1024 * 1024
EXTS = {".parquet", ".npz", ".npy", ".pt", ".joblib", ".cbm"}


def evict_once():
    freed = 0
    for p in ROOT.rglob("*"):
        if ".venv" in p.parts or p.suffix not in EXTS:
            continue
        try:
            size = p.stat().st_size
            if size < MIN_BYTES:
                continue
            fd = os.open(p, os.O_RDONLY)
            try:
                os.posix_fadvise(fd, 0, 0, os.POSIX_FADV_DONTNEED)
            finally:
                os.close(fd)
            freed += size
        except OSError:
            pass
    return freed


if __name__ == "__main__":
    while True:
        evict_once()
        time.sleep(30)
