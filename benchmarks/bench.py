"""Time one gpu-ed solve of the prescribed paired plaquette and save outputs for cross-device checks.

    python benchmarks/bench.py OUT_DIR --baths 12 --mode optimized [--repeat 2] [--matvec]

Writes OUT_DIR/<tag>.json (timings, device, convergence, accuracy diagnostics) and
OUT_DIR/<tag>.npz (E0, cluster Green function on the Matsubara and real-axis meshes) for
`benchmarks/report.py`. Each repeat is a fresh Solver in the same process; the first one
includes CUDA kernel compilation (NVRTC) and is reported separately.

Modes
  default    fast engine, Lanczos ground state, block-Lanczos Lehmann form
  optimized  canonical bath rotation + preconditioned ground solver (same Lehmann form)
  staged     default + host-staged two-column recurrence (for cards that cannot hold the
             13-bath Krylov columns)
  ground     ground state only (fused Lanczos); with --U 0 the energy is compared with the
             exact quadratic (Bogoliubov) value, a full-dimension check of the kernels' indexing
  grid       pointwise resolvent (gpu_ed.fixed_grid, packed, rotated) on the same frequencies:
             a different algorithm, used as a cross-check of the Lehmann matrices, not a headline

While the solves run, a thread samples nvidia-smi clocks, power and memory every second.
"""
import argparse
import hashlib
import json
import os
import platform
import subprocess
import sys
import threading
import time
from pathlib import Path

import numpy as np

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE.parent / 'examples'))

FREQ = np.array([0.05, 0.2, 1.0, 5.0])          # Matsubara check frequencies, units of t
GRID = np.linspace(-1.0, 0.0, 101)               # real-axis convergence grid
ETA = 0.05
TOL = 1e-12
PROBLEMS = {8: (2, 0, False), 12: (3, 0, False), 13: (3, 1, False), 14: (3, 0, True)}   # baths -> (nodes, extra, antinodal)


def nvidia_smi():
    q = 'name,memory.total,driver_version,clocks.sm,clocks.max.sm,clocks.mem,power.limit,temperature.gpu'
    try:
        out = subprocess.run(['nvidia-smi', f'--query-gpu={q}', '--format=csv,noheader,nounits'],
                             capture_output=True, text=True, timeout=30, check=True).stdout
        return dict(zip(q.split(','), [s.strip() for s in out.splitlines()[0].split(',')]))
    except Exception as e:
        return dict(error=repr(e))


class Sampler(threading.Thread):
    """nvidia-smi SM clock, power, utilization and memory once per interval."""
    Q = 'clocks.sm,clocks.mem,power.draw,utilization.gpu,memory.used,temperature.gpu'

    def __init__(self, interval=1.0):
        super().__init__(daemon=True)
        self.interval, self.rows, self.stop = interval, [], threading.Event()

    def run(self):
        while not self.stop.wait(self.interval):
            try:
                out = subprocess.run(['nvidia-smi', f'--query-gpu={self.Q}', '--format=csv,noheader,nounits'],
                                     capture_output=True, text=True, timeout=10).stdout.splitlines()[0]
                self.rows.append([time.time()] + [float(x) for x in out.split(',')])
            except Exception:
                pass

    def summary(self, t0, t1):
        rows = np.array([r for r in self.rows if t0 <= r[0] <= t1])
        if not len(rows):
            return None
        keys = self.Q.split(',')
        return dict(samples=len(rows), **{k: dict(min=float(rows[:, i + 1].min()), median=float(np.median(rows[:, i + 1])),
                                                   max=float(rows[:, i + 1].max())) for i, k in enumerate(keys)})


def source_hashes():
    import gpu_ed
    root = Path(gpu_ed.__file__).parent
    h = hashlib.sha256()
    for f in sorted(root.glob('*.py')):
        h.update(f.name.encode() + f.read_bytes())
    return h.hexdigest()


def git_commit():
    try:
        return subprocess.run(['git', '-C', str(HERE), 'rev-parse', 'HEAD'], capture_output=True,
                              text=True, timeout=10).stdout.strip() or None
    except Exception:
        return None


def device_record(cp):
    dev = cp.cuda.Device()
    props = cp.cuda.runtime.getDeviceProperties(dev.id)
    free, total = cp.cuda.runtime.memGetInfo()
    return dict(name=props['name'].decode(), sm_count=int(props['multiProcessorCount']),
                compute_capability=f'{props["major"]}.{props["minor"]}', total_bytes=int(total),
                free_bytes_at_start=int(free), cuda_runtime=cp.cuda.runtime.runtimeGetVersion(),
                cuda_driver=cp.cuda.runtime.driverGetVersion(), cupy=cp.__version__,
                numpy=np.__version__, python=platform.python_version(), smi=nvidia_smi())


def matvec_bench(cp, imp, samples=10):
    """Median time of one Hamiltonian application on the R0, Sz=0 sector (one column)."""
    from gpu_ed import Solver
    from gpu_ed.basis import Sector
    s = Solver(imp, engine='fast', log=lambda m: None)
    sec = Sector(s.basis, 0, 0)
    mv = s.factory(sec)
    x = cp.random.RandomState(31).standard_normal(sec.dim)
    times = []
    for _ in range(samples + 2):
        cp.cuda.Device().synchronize()
        t = time.perf_counter()
        y = mv(x)
        cp.cuda.Device().synchronize()
        times.append(time.perf_counter() - t)
        del y
    del x, mv, s
    cp.get_default_memory_pool().free_all_blocks()
    t = sorted(times[2:])
    return dict(dimension=int(sec.dim), samples=len(t), median_s=t[len(t) // 2], min_s=t[0], max_s=t[-1],
                # One read of x and one write of y in FP64: a lower bound on memory traffic.
                vector_gbps_lower_bound=16 * sec.dim / t[len(t) // 2] / 1e9)


def exact_quadratic_energy(imp):
    lam = np.linalg.eigvalsh(imp.nambu())
    return float(lam[lam < 0].sum() + np.trace(imp.h_dn))


def ground_once(cp, imp):
    from gpu_ed import Solver
    cp.cuda.Device().synchronize()
    start = time.perf_counter()
    log = []
    s = Solver(imp, engine='fast', log=lambda m: (log.append(m), print(m, flush=True)))
    gs = s.ground_state(0, 0)
    cp.cuda.Device().synchronize()
    rec = dict(seconds_total=time.perf_counter() - start, seconds_ground=s.timing.get('ground_state'),
               dimension=int(s.gs_sector.dim), E0=float(gs['E0']), E1=gs['E1'], residual=float(gs['residual']),
               ground_iterations=int(gs['iterations']), converged=bool(gs['converged']),
               pool_held_bytes=int(cp.get_default_memory_pool().total_bytes()), log=log)
    if not np.any(imp.U):
        rec['E0_exact_quadratic'] = exact_quadratic_energy(imp)
        rec['E0_error'] = abs(rec['E0'] - rec['E0_exact_quadratic'])
    del s, gs
    cp.get_default_memory_pool().free_all_blocks()
    return rec, dict(E0=np.float64(rec['E0']))


def grid_once(cp, imp, nmax=600):
    from gpu_ed import fixed_grid
    zs = np.concatenate([1j * FREQ, GRID + 1j * ETA])
    cp.cuda.Device().synchronize()
    start = time.perf_counter()
    G, info = fixed_grid(imp, zs, tol=TOL, nmax=nmax, packed=True, rotate=True, log=lambda m: print(m, flush=True))
    cp.cuda.Device().synchronize()
    rec = dict(seconds_total=time.perf_counter() - start, converged=True,
               pool_held_bytes=int(cp.get_default_memory_pool().total_bytes()),
               info=json.loads(json.dumps(info, default=lambda v: v.item() if hasattr(v, 'item') else str(v))))
    rec['E0'] = float(info['energy'])
    cp.get_default_memory_pool().free_all_blocks()
    return rec, dict(matsubara=np.asarray(G[:len(FREQ)]), real=np.asarray(G[len(FREQ):]))


def solve_once(cp, imp, mode, nmax=600):
    if mode == 'grid':
        return grid_once(cp, imp, nmax)
    if mode == 'ground':
        return ground_once(cp, imp)
    from gpu_ed import Solver, lehmann_green
    pool = cp.get_default_memory_pool()
    cp.cuda.Device().synchronize()
    start = time.perf_counter()
    offset = 0.0
    if mode == 'optimized':
        from gpu_ed import rotate_bath
        imp, offset = rotate_bath(imp)
    log = []
    s = Solver(imp, engine='fast', log=lambda m: (log.append(m), print(m, flush=True)))
    t_setup = time.perf_counter() - start
    gs = s.ground_state(0, 0, preconditioned=mode == 'optimized')
    L = s.lehmann(FREQ, real_grid=GRID, eta=ETA, tol=TOL, nmax=nmax, staged_block=mode == 'staged')
    cp.cuda.Device().synchronize()
    total = time.perf_counter() - start
    rec = dict(seconds_total=total, seconds_setup=t_setup,
               seconds_ground=s.timing.get('ground_state'), seconds_lehmann=s.timing.get('lehmann'),
               dimension=int(s.gs_sector.dim), E0=float(gs['E0'] + offset), bath_energy_offset=float(offset),
               residual=float(gs['residual']), ground_iterations=int(gs['iterations']),
               converged=bool(all(i['converged'] for i in L['info'])),
               blocks=[{k: v for k, v in i.items()} for i in L['info']],
               lehmann_steps=int(sum(i['steps'] for i in L['info'] if not i.get('derived'))),
               poles=int(len(L['W'])), spin_flip_used=bool(L['spin_flip'].get('used')),
               zeroth_moment_error=float(np.max(abs(L['Q'].T @ L['Q'] - np.eye(L['Q'].shape[1])))),
               pool_held_bytes=int(pool.total_bytes()), log=log)
    rec['hamiltonian_applications'] = rec['ground_iterations'] + rec['lehmann_steps']
    out = dict(E0=np.float64(rec['E0']), matsubara=lehmann_green(L, 1j * FREQ), real=lehmann_green(L, GRID + 1j * ETA))
    del s, L, gs
    pool.free_all_blocks()
    return rec, out


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument('out', type=Path)
    ap.add_argument('--baths', type=int, choices=sorted(PROBLEMS), default=12)
    ap.add_argument('--mode', choices=('default', 'optimized', 'staged', 'grid', 'ground'), default='optimized')
    ap.add_argument('--repeat', type=int, default=1, help='solves in this process (the first includes compilation)')
    ap.add_argument('--matvec', action='store_true', help='also time single Hamiltonian applications')
    ap.add_argument('--U', type=float, default=8.0, help='cluster Hubbard U (0 enables the exact quadratic check)')
    ap.add_argument('--nmax', type=int, default=600, help='Krylov step limit per block')
    ap.add_argument('--pool-gib', type=float, help='CuPy memory-pool limit')
    ap.add_argument('--tag', help='output name (default: b<baths>-<mode>)')
    a = ap.parse_args()

    os.environ.setdefault('OMP_NUM_THREADS', '1')
    import cupy as cp
    from prescribed_plaquette import prescribed_plaquette
    if a.pool_gib:
        cp.get_default_memory_pool().set_limit(size=int(a.pool_gib * 2**30))
    tag = a.tag or f'b{a.baths}-{a.mode}'
    a.out.mkdir(parents=True, exist_ok=True)
    nodes, extra, antinodal = PROBLEMS[a.baths]
    imp = prescribed_plaquette(nodes, extra, U=a.U, antinodal=antinodal)
    rec = dict(tag=tag, baths=a.baths, mode=a.mode, U=a.U, nmax=a.nmax, tol=TOL, freq=FREQ.tolist(), eta=ETA,
               real_grid=[GRID[0], GRID[-1], len(GRID)], device=device_record(cp),
               gpu_ed_sha256=source_hashes(), git_commit=git_commit(), pool_limit_gib=a.pool_gib,
               attempt=int(os.environ.get('RUN_ATTEMPT', '1')), runs=[], started_unix=time.time())
    path = a.out / f'{tag}.json'

    def save():
        path.write_text(json.dumps(rec, indent=2, default=lambda v: v.item() if hasattr(v, 'item') else str(v)) + '\n')

    if a.matvec:
        rec['matvec'] = matvec_bench(cp, imp)
        save()
    sampler = Sampler()
    sampler.start()
    for i in range(a.repeat):
        t0 = time.time()
        r, out = solve_once(cp, imp, a.mode, a.nmax)
        r['index'], r['phase'] = i, 'cold' if i == 0 else 'warm'
        r['smi'] = sampler.summary(t0, time.time())
        rec['runs'].append(r)
        print(json.dumps({k: r.get(k) for k in ('index', 'seconds_total', 'seconds_ground', 'seconds_lehmann',
                                                'E0', 'E0_error', 'residual', 'converged')}), flush=True)
        if i == 0:
            np.savez_compressed(a.out / f'{tag}.npz', **{k: v for k, v in out.items() if v is not None})
        else:
            prev = np.load(a.out / f'{tag}.npz')
            r['repeat_max_green_diff'] = float(max(np.max(abs(out['matsubara'] - prev['matsubara'])),
                                                   np.max(abs(out['real'] - prev['real']))))
        save()
    sampler.stop.set()
    rec['device']['smi_end'] = nvidia_smi()
    rec['finished_unix'] = time.time()
    save()
    return 0 if all(r['converged'] for r in rec['runs']) else 2


if __name__ == '__main__':
    sys.exit(main())
