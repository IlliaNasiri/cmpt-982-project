#!/bin/bash
# Runs every benchmark one after another (never in parallel, so timings are clean).
#   bash run_all.sh        then wait; results land in fwd_all_ada.txt, fwd_tuning_ada.txt, results_bwd.txt
cd "$(dirname "$0")"
pkill -9 ninja 2>/dev/null; find ~/.cache/torch_extensions -name lock -delete 2>/dev/null
python -u bench_fwd_all.py 2>&1 | tee fwd_all_ada.txt
python -u bench_bwd.py     2>&1 | tee results_bwd.txt
python -u bench.py         2>&1 | tee fwd_tuning_ada.txt
echo "ALL DONE"
