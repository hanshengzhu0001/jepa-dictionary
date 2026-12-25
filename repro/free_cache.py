"""Keep the dataset's pages out of the Linux page cache while a side job runs (no sudo).

On the Jetson CPU and GPU share 122 GB. Training reads refill the page cache within ~90 s, MemFree
falls to ~1 GB, and a second GPU job stalls in kernel reclaim (100% sys CPU). Dropped pages are
clean copies of the file, so this is safe while training runs: they are re-read from the SSD.

  python3 free_cache.py               drop once
  python3 free_cache.py <command...>  drop every 5 s while <command> runs; returns its exit code
"""
import os, subprocess, sys
DATA = os.path.expanduser("~/jepa_data/datasets")  # every dataset, including running downloads

def drop():
    for folder, _, names in os.walk(DATA):
        for name in names:
            try:
                fd = os.open(os.path.join(folder, name), os.O_RDONLY)
            except OSError:  # renamed or removed meanwhile (a download finishing)
                continue
            os.posix_fadvise(fd, 0, 0, os.POSIX_FADV_DONTNEED)
            os.close(fd)

drop()
if len(sys.argv) > 1:
    proc = subprocess.Popen(sys.argv[1:])
    while True:
        try:
            sys.exit(proc.wait(timeout=5))
        except subprocess.TimeoutExpired:
            drop()
