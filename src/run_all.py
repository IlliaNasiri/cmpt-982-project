"""Runs the forward benchmark (all 4 kernels) and then the backward benchmark, one after the other.
   python -u run_all.py | tee results_ada.txt"""
import os, runpy, sys
here = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, here)
print("################  FORWARD  ################", flush=True)
runpy.run_path(os.path.join(here, "bench_fwd_all.py"), run_name="fwd_all")
print("\n################  BACKWARD  ################", flush=True)
runpy.run_path(os.path.join(here, "bench_bwd.py"), run_name="bwd_all")
print("\nDONE")
