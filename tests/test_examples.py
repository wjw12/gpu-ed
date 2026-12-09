"""CPU-only checks of the benchmark example Hamiltonian (no CUDA required)."""
import sys
from pathlib import Path

import numpy as np
import pytest

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / 'examples'))
from prescribed_plaquette import prescribed_plaquette

from gpu_ed.basis import Basis, IrrepModel, Sector


@pytest.mark.parametrize('nodes, extra, antinodal, dim', [
    (2, 0, False, 676_732), (3, 0, False, 150_279_750), (3, 1, False, 583_420_860), (3, 0, True, 2_268_821_720)])
def test_prescribed_plaquette_labels_and_dimension(nodes, extra, antinodal, dim):
    imp = prescribed_plaquette(nodes, extra, antinodal=antinodal)
    model = IrrepModel(imp)                      # raises if the given labels break C2v
    if extra == 0:                               # every orbital is coupled: labels can be inferred
        imp.bath_labels = None
        assert np.array_equal(IrrepModel(imp).labels, model.labels)
    assert Sector(Basis(model.labels), 0, 0).dim == dim
