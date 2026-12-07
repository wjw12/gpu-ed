import json
import sys
from pathlib import Path

import numpy as np
import pytest

cp = pytest.importorskip('cupy')
if cp.cuda.runtime.getDeviceCount() == 0:
    pytest.skip('no CUDA device available', allow_module_level=True)

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / 'examples'))
from synthetic_c2v import synthetic_c2v_impurity

from gpu_ed import Solver, lehmann_green, read_problem_npz, write_problem_npz
from gpu_ed.cli import main as cli_main
from dense_reference import solve as dense_solve

FREQS = [0.05, 0.2, 1.0]


def lowest_r0(s):
    best = None
    for R in range(4):
        r = s.ground_state(0, R)
        if best is None or r['E0'] < best[1]['E0']:
            best = (R, r)
    s.ground_state(0, best[0])
    return best[0]


def exact_u0(imp):
    T = imp.nambu()
    lam = np.linalg.eigvalsh(T)
    E = lam[lam < 0].sum() + np.trace(imp.h_dn)
    M, ns = imp.M, imp.ns
    cluster = list(range(ns)) + [M + i for i in range(ns)]
    G = np.array([np.linalg.inv(1j * w * np.eye(2 * M) - T)[np.ix_(cluster, cluster)] for w in FREQS])
    return E, G


@pytest.mark.parametrize('engine', ['free', 'fast'])
def test_u0_exact(engine):
    imp = synthetic_c2v_impurity(nb=1, U=0.0)
    E_exact, G_exact = exact_u0(imp)
    s = Solver(imp, engine=engine, log=lambda m: None)
    lowest_r0(s)
    G = s.green(FREQS, nmax=200)
    assert abs(s.gs['E0'] - E_exact) < 1e-9
    assert np.abs(G - G_exact).max() < 1e-8


@pytest.mark.parametrize('engine', ['sparse', 'free', 'fast'])
def test_small_interacting_problem_against_dense_reference(engine):
    imp = synthetic_c2v_impurity(nb=1, U=1.5)
    E_dense, G_dense = dense_solve(imp, FREQS)
    s = Solver(imp, engine=engine, log=lambda m: None)
    lowest_r0(s)
    G = s.green(FREQS, nmax=250)
    assert abs(s.gs['E0'] - E_dense) < 1e-9
    assert np.abs(G - G_dense).max() < 5e-9


def test_spin_flip_lehmann_matches_explicit_hole_run():
    imp = synthetic_c2v_impurity(nb=1, U=1.5)
    s = Solver(imp, engine='fast', log=lambda m: None)
    s.ground_state(0, 0)
    L_auto = s.lehmann(FREQS, tol=1e-10, nmax=300, spin_flip='auto')
    L_both = s.lehmann(FREQS, tol=1e-10, nmax=300, spin_flip=False)
    assert L_auto['spin_flip']['used']
    zs = [1j * w for w in FREQS]
    assert np.abs(lehmann_green(L_auto, zs) - lehmann_green(L_both, zs)).max() < 1e-9
    assert all(x['converged'] for x in L_auto['info'])


def test_pyqcm_text_format_roundtrip(tmp_path):
    from gpu_ed import read_pyqcm
    from gpu_ed.io import nambu_matrix

    imp = synthetic_c2v_impurity(nb=1, U=1.5)
    path = tmp_path / 'impurity.tsv'
    with path.open('w') as f:
        f.write('n_sites: 4\nn_bath: 1\nmixing: 1\nsites\n')
        for site in imp.sites:
            f.write(' '.join(map(str, site)) + '\n')
        f.write('tij\n')
        for row in nambu_matrix(imp):
            f.write(' '.join(f'{x:.17g}' for x in row) + '\n')
        f.write('interactions\n')
        for i, u in enumerate(imp.U):
            f.write(f'{i} {i + imp.M} {u:.17g}\n')
    back = read_pyqcm(path)
    assert np.allclose(back.h_up, imp.h_up, atol=1e-13)
    assert np.allclose(back.h_dn, imp.h_dn, atol=1e-13)
    assert np.allclose(back.delta, imp.delta, atol=1e-13)
    assert np.allclose(back.U, imp.U, atol=1e-13)


def test_npz_roundtrip_and_cli(tmp_path):
    imp = synthetic_c2v_impurity(nb=1, U=1.5)
    problem = tmp_path / 'problem.npz'
    solution = tmp_path / 'solution.npz'
    write_problem_npz(problem, imp)
    back = read_problem_npz(problem)
    assert np.array_equal(back.h_up, imp.h_up)
    assert np.array_equal(back.h_dn, imp.h_dn)
    assert np.array_equal(back.delta, imp.delta)
    assert np.array_equal(back.U, imp.U)
    assert back.bath_labels == imp.bath_labels

    rc = cli_main([str(problem), str(solution), '--engine', 'fast', '--tol', '1e-10', '--nmax', '300',
                   '--preconditioned', '--bath-rotation', '--staged-block', '--staged-fraction', '0'])
    assert rc == 0
    out = np.load(solution)
    assert bool(out['converged'])
    assert abs(float(out['E0']) - (-4.125078392923164)) < 1e-9
    assert str(out['ground_method']) == 'preconditioned'
    assert bool(out['bath_rotation'])
    info = json.loads(str(out['info']))
    assert len(info) == 8
    assert all(x['converged'] for x in info)
    assert any(x.get('paged') for x in info)
