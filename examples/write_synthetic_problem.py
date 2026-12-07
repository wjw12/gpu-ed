"""Write a small synthetic NPZ impurity problem for trying gpu-ed-solve."""
import argparse
from pathlib import Path
import sys

sys.path.insert(0, str(Path(__file__).resolve().parent))
from synthetic_c2v import synthetic_c2v_impurity
from gpu_ed import write_problem_npz

ap = argparse.ArgumentParser()
ap.add_argument('output')
ap.add_argument('--nb', type=int, default=1)
ap.add_argument('--U', type=float, default=1.5)
a = ap.parse_args()
write_problem_npz(a.output, synthetic_c2v_impurity(nb=a.nb, U=a.U))
print(f'wrote {a.output}: 4 cluster orbitals, {a.nb} bath orbital(s), U={a.U}')
