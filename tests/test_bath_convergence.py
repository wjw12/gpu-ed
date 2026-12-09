"""CPU-only checks of the bath-convergence example (no CUDA required)."""
import sys
from pathlib import Path

import numpy as np
import pytest

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / 'examples'))
import bath_convergence as bc
from prescribed_plaquette import prescribed_plaquette

from gpu_ed.basis import Basis, IrrepModel, Sector

DIMS = {'8': 676_732, '10a': 10_032_120, '10b': 10_032_120, '12a': 150_281_862, '12b': 150_281_862,
        '14a': 2_268_824_580, '14b': 2_268_824_580,
        '10-odd': 10_031_856, '12-odd': 150_279_750, '13a': 583_420_860, '13b': 583_420_860}


@pytest.mark.parametrize('name', sorted(bc.SETS))
def test_labels_and_dimension(name):
    nodes = bc.SETS[name]
    imp = bc.discretized_plaquette(nodes)
    model = IrrepModel(imp)                      # raises if the given labels break C2v
    imp.bath_labels = None                       # every orbital is coupled: labels can be inferred
    assert np.array_equal(IrrepModel(imp).labels, model.labels)
    assert imp.nb == sum(nodes)
    assert Sector(Basis(model.labels), 0, 0).dim == DIMS[name]


@pytest.mark.parametrize('n', [2, 3])
def test_equal_nodes_is_the_prescribed_plaquette(n):
    a, b = bc.discretized_plaquette((n,) * 4), prescribed_plaquette(n)
    assert np.allclose(a.h_up, b.h_up, atol=1e-15) and np.allclose(a.delta, b.delta, atol=1e-15)
    assert a.bath_labels == b.bath_labels


def test_irrep_green_function_matches_the_full_quadratic_problem():
    nodes = (2, 3, 4, 3)
    imp = bc.discretized_plaquette(nodes, U=0.0)
    T, M = imp.nambu(), imp.M
    zs = np.array([0.3j, 0.5 + 0.1j])
    for k in range(4):
        P = np.zeros((2 * M, 2))
        P[:4, 0] = P[M:M + 4, 1] = bc.pattern(k) / 2
        full = np.array([P.T @ np.linalg.inv(z * np.eye(2 * M) - T) @ P for z in zs])
        assert abs(full - bc.noninteracting_green(k, zs, nodes[k])).max() < 1e-13


def test_discretizations_approach_one_continuum():
    """Gauss rules of increasing order converge to the same (closed-form) hybridization function.

    Below the level spacing the convergence is not monotonic: an odd rule has a level at zero.
    """
    zs = 1j * bc.matsubara(n=40)[5:]             # omega >= 0.69 t
    for k in range(4):
        exact = bc.hybridization(k, zs)
        err = [abs(bc.hybridization(k, zs, n) - exact).max() for n in (2, 3, 4, 8, 16, 64)]
        assert all(a > b for a, b in zip(err, err[1:])) and err[-1] < 1e-13
        low = np.array([0.05j])
        assert abs(bc.hybridization(k, low, 400) - bc.hybridization(k, low)).max() < 1e-9
        # the high-frequency tail is fixed by the total weight, exact for every n
        z = np.array([200j])
        assert abs(bc.hybridization(k, z, 2) - bc.hybridization(k, z)).max() < 1e-7
