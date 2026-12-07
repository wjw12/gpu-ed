import sys
from pathlib import Path

import numpy as np
import pytest

cp = pytest.importorskip('cupy')
if cp.cuda.runtime.getDeviceCount() == 0:
    pytest.skip('no CUDA device available', allow_module_level=True)

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / 'examples'))
from synthetic_c2v import synthetic_c2v_impurity

from gpu_ed import Impurity, Solver, fixed_grid, lehmann_green, rotate_bath
from dense_reference import solve as dense_solve

FREQ = np.array([0.05, 0.2, 1.0])
GRID = np.array([-0.1, 0.0, 0.1])
ETA = 0.01
ZS = np.r_[1j * FREQ, GRID + 1j * ETA]


def small_axis_symmetric(spin_shift=0.0, normal=False):
    h = np.array([[-2., -1., -1., .3], [-1., -2., .3, -1.],
                  [-1., .3, -2., -1.], [.3, -1., -1., -2.]])
    delta = np.array([[0., .22, -.22, 0.], [.22, 0., 0., -.22],
                      [-.22, 0., 0., .22], [0., -.22, .22, 0.]])
    return Impurity(4, 0, h, h + spin_shift * np.eye(4), delta * (not normal), np.full(4, 1.),
                    [(0, 0, 0), (1, 0, 0), (0, 1, 0), (1, 1, 0)])


def test_specialized_recurrences_match_dense_reference():
    imp = small_axis_symmetric()
    energy, target = dense_solve(imp, FREQ, zs=ZS)
    solver = Solver(imp, engine='fast', log=lambda m: None)
    ground = solver.ground_state(0, 0)
    assert abs(ground['E0'] - energy) < 1e-10

    poles = solver.lehmann(FREQ, real_grid=GRID, eta=ETA, tol=1e-11, nmax=300)
    direct = solver.lehmann(FREQ, real_grid=GRID, eta=ETA, tol=1e-11, nmax=300,
                            spin_flip=False, axis_exchange=False,
                            parity_chains=False, two_blocks=False)
    for result in (poles, direct):
        assert all(row['converged'] for row in result['info'])
        assert np.max(np.abs(lehmann_green(result, ZS) - target)) < 1e-9
    assert poles['spin_flip']['used']
    assert poles['axis_exchange'] is not None
    assert any(row.get('derived') for row in poles['info'])


def test_fixed_grid_packed_rotation_matches_dense_reference():
    imp = small_axis_symmetric()
    _, target = dense_solve(imp, FREQ, zs=ZS)
    green, info = fixed_grid(imp, ZS, tol=1e-11, nmax=300,
                             packed=True, rotate=True, log=lambda m: None)
    assert np.max(np.abs(green - target)) < 1e-9
    assert info['spin_used']
    assert info['exchange'] is not None
    assert any(row.get('source') == 'parity pair' for row in info['blocks'])


def test_preconditioned_ground_state_matches_dense_reference():
    imp = small_axis_symmetric()
    energy, _ = dense_solve(imp, FREQ, zs=ZS)
    solver = Solver(imp, engine='fast', log=lambda m: None)
    ground = solver.ground_state(0, 0, preconditioned=True)
    assert ground['converged']
    assert ground['E1'] is None
    assert abs(ground['E0'] - energy) < 1e-10
    assert ground['residual'] < 1e-10


def test_bath_rotation_preserves_interacting_ground_energy():
    imp = synthetic_c2v_impurity(nb=1, U=1.5)
    for q in range(imp.ns, imp.M):
        hop = imp.h_up[:imp.ns, q]
        if np.linalg.norm(hop):
            imp.delta[:imp.ns, q] = imp.delta[q, :imp.ns] = 0.31 * hop
    rotated, offset = rotate_bath(imp)
    assert np.max(np.abs(rotated.delta[:imp.ns, imp.ns:])) < 1e-13

    original_solver = Solver(imp, engine='fast', log=lambda m: None)
    rotated_solver = Solver(rotated, engine='fast', log=lambda m: None)
    original = original_solver.ground_state(0, 0)
    rotated_ground = rotated_solver.ground_state(0, 0)
    assert abs((rotated_ground['E0'] + offset) - original['E0']) < 1e-10


def test_host_staged_block_matches_device_resident_block():
    imp = synthetic_c2v_impurity(nb=1, U=1.5)
    freqs = [0.05, 0.2, 1.0]
    zs = [1j * w for w in freqs]
    results = []
    for staged in (False, True):
        solver = Solver(imp, engine='fast', log=lambda m: None)
        solver.ground_state(0, 0)
        kwargs = dict(staged_block=staged, staged_fraction=0.0) if staged else {}
        results.append(solver.lehmann(freqs, tol=1e-9, nmax=100, every=2, **kwargs))
    device, staged = results
    assert all(row['converged'] for row in staged['info'])
    assert any(row.get('paged') for row in staged['info'])
    assert np.max(np.abs(lehmann_green(device, zs) - lehmann_green(staged, zs))) < 1e-9


def test_slater_start_lanczos_reaches_same_ground_energy():
    imp = synthetic_c2v_impurity(nb=1, U=1.5)
    solver = Solver(imp, engine='fast', log=lambda m: None)
    ground = solver.ground_state(0, 0, slater_start=True)
    assert ground['converged']
    assert ground['slater_start_used']
    assert ground['E1'] is None
    assert abs(ground['E0'] - (-4.125078392923163)) < 1e-10
