# Report measurements

`report_bench.py` produces every number in the report from this repo's code, in one process on one GPU, with the
same inputs for every kernel. `summarize_report.py` turns its CSVs into the report tables (`SUMMARY.md`) and
`plot_report.py` draws the figures.

```bash
git submodule update --init third_party/cutlass
python setup.py build_ext --inplace
python -I bench/report_bench.py results/<gpu>/report      # about 15 min on an RTX 2000 Ada (builds are cached after)
python3 bench/summarize_report.py results/<gpu>/report
python3 bench/plot_report.py results/<gpu>/report
```

Protocol: CUDA events, 3 warm-up launches, then the median of 8 (N = 16384), 20 (N ≤ 4096) or 50 (N = 1024)
launches; every kernel is timed once per round and the table value is the median of 3 rounds. Memory is the peak
extra allocation of one call. Errors are against a float64 reference computed in row chunks. Block lists and
element masks are built outside the timed region (their cost is in `sparse_list_build.csv`).

| Name in the tables | Code |
|---|---|
| K1, K2 | `csrc/fwd_v1.cu`, `csrc/fwd_v2.cu` |
| K3 | `csrc/fwd_v3.cu`; at d = 128 built with `-DBR_ROWS=64` (the 32-row default is listed too) |
| v4 | `csrc/fwd_v4.cu` (`attention(..., forward="v4")`) |
| K4 and its steps | `csrc/fwd_k4_ablate.cu` with the switches listed in the file; no switch = K5_CuTe, bit-identical to `fwd_cute` |
| K5_CuTe | `csrc/fwd_cute.cu` (library default forward) |
| naive | `csrc/naive.cu` (S stored N × N) |
| bwd v1–v4 | `csrc/bwd_v1.cu` … `csrc/bwd_v4.cu` (v4 = library backward) |
| sparse K5_CuTe, v4 sparse | `fwd_cute` / `fwd_v4` with the CSR block lists; backward `bwd_v4` with CSR + CSC lists |
| order | sparse K5_CuTe, `heavy_first=True` (default) vs `False` |
| Bc sweep | sparse K5_CuTe, `Bc` argument of `fwd_cute` |

## Runs in this repo (Dec 7)

- `results/nvidia_rtx_2000_ada_generation/report/`: the report's numbers (secb1013-d10, GPU idle, no other users):
  CSVs, `SUMMARY.md`, `plots/`, `run.log`, `env_start.txt` / `env_end.txt`.
- `results/nvidia_rtx_2000_ada_generation/report_replicate_d07/`: the same script at the same time on a second
  RTX 2000 Ada (secb1013-d07). Every time at N = 16384 is 0.96–1.09× the d10 value (median 0.987), and every ratio
  in the tables (× SDPA, ablation steps, heaviest-first gain) agrees to within about 1%.
