"""Command-line exact-diagonalisation solve of an NPZ impurity problem.

Usage: gpu-ed-solve problem.npz solution.npz [options]

The ground state is solved in sector R0, Sz=0. The solution file contains E0,
E1, residual, iteration count, per-irrep poles W<a> and Nambu-pair weights q<a>,
convergence records, timings, and the spin-flip guard record.
"""
import argparse, json, sys, time

import numpy as np

from .io import read_problem_npz
from .solver import Solver


def build_parser():
    ap = argparse.ArgumentParser(prog='gpu-ed-solve')
    ap.add_argument('problem')
    ap.add_argument('solution')
    ap.add_argument('--check', type=float, nargs='+', default=None,
                    help='Matsubara convergence frequencies (default: 0.005 0.01 0.02 0.05 0.2 1 5 20)')
    ap.add_argument('--real', type=float, nargs=3, default=None, metavar=('LO', 'HI', 'STEP'),
                    help='also converge on the real axis on this grid, at --eta')
    ap.add_argument('--eta', type=float, default=None)
    ap.add_argument('--tol', type=float, default=1e-10)
    ap.add_argument('--nmax', type=int, default=600)
    ap.add_argument('--every', type=int, default=10)
    ap.add_argument('--engine', choices=('sparse', 'free', 'fast'), default='fast')
    ap.add_argument('--pool-gib', type=float, default=None,
                    help='optional CuPy memory-pool limit in GiB')
    ap.add_argument('--no-spin-flip', action='store_true',
                    help='compute every hole Krylov run instead of deriving it when the guard accepts')
    return ap


def main(argv=None):
    a = build_parser().parse_args(argv)
    if a.real is not None and a.eta is None:
        raise SystemExit('--real requires --eta')

    t0 = time.perf_counter()
    import cupy as cp
    if a.pool_gib is not None:
        cp.get_default_memory_pool().set_limit(size=int(a.pool_gib * 2**30))

    imp = read_problem_npz(a.problem)
    s = Solver(imp, engine=a.engine, log=lambda m: print(m, flush=True))
    gs = s.ground_state(0, 0)
    check = a.check if a.check is not None else [0.005, 0.01, 0.02, 0.05, 0.2, 1.0, 5.0, 20.0]
    grid = np.arange(a.real[0], a.real[1] + a.real[2] / 2, a.real[2]) if a.real else None
    L = s.lehmann(check, real_grid=grid, eta=a.eta, tol=a.tol, nmax=a.nmax, every=a.every,
                  spin_flip=False if a.no_spin_flip else 'auto')
    out = dict(E0=gs['E0'], E1=np.nan if gs['E1'] is None else gs['E1'], residual=gs['residual'],
               iterations=gs['iterations'], ns=imp.ns, nb=imp.nb,
               info=json.dumps(L['info'], default=lambda o: o.item()),
               timing=json.dumps(dict(s.timing, total=time.perf_counter() - t0,
                                      gpu_pool_held_gib=cp.get_default_memory_pool().total_bytes() / 2**30)),
               converged=all(i['converged'] for i in L['info']),
               spin_flip=json.dumps(L['spin_flip'], default=lambda o: o.item()))
    for k, (W, q) in L['blocks'].items():
        out[f'W{k}'], out[f'q{k}'] = W, q
    np.savez(a.solution, **out)
    print(json.dumps(dict(E0=gs['E0'], E1=gs['E1'], residual=gs['residual'], converged=out['converged'],
                          spin_flip=L['spin_flip'],
                          steps=[i['steps'] for i in L['info']], timing=json.loads(out['timing'])),
                     default=lambda o: o.item()), flush=True)
    return 0 if out['converged'] else 2


if __name__ == '__main__':
    sys.exit(main())
