#!/bin/bash
# Build, test, benchmark (one after another, never in parallel, so timings are clean), plot.
# Results: results/<gpu>/*.json, *.png and *.txt.   Usage: bash run_all.sh
set -e
cd "$(dirname "$0")"
export TORCH_CUDA_ARCH_LIST="$(python -c 'import torch; print("%d.%d" % torch.cuda.get_device_capability())')"
GPU="$(python -c 'import re, torch; print(re.sub(r"[^a-z0-9]+", "_", torch.cuda.get_device_name().lower()).strip("_"))')"
OUT="results/$GPU"; mkdir -p "$OUT"

pip install -e . --no-build-isolation
python -m pytest tests -q 2>&1 | tee "$OUT/tests.txt"
for b in fwd bwd sparse; do python -u bench/bench_$b.py 2>&1 | tee "$OUT/$b.txt"; done
python bench/plot.py
