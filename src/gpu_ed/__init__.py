"""GPU exact-diagonalisation impurity solver for real singlet-Nambu plaquette problems."""

from .impurity import Impurity, extend_bath, from_nambu, read_pyqcm
from .rotation import rotate_bath

__version__ = '0.2.0'
__all__ = [
    'Impurity', 'extend_bath', 'from_nambu', 'read_pyqcm', 'rotate_bath',
    'read_problem_npz', 'write_problem_npz', 'Solver', 'lehmann_green', 'fixed_grid',
]


def __getattr__(name):
    """Import IO or CUDA-dependent solver symbols on first use.

    This keeps the lightweight input-model and PyQCM-format parser usable in an
    environment where CuPy is not yet installed; requesting Solver still raises
    the normal CuPy import error.
    """
    if name in ('read_problem_npz', 'write_problem_npz'):
        from . import io
        value = getattr(io, name)
    elif name in ('Solver', 'lehmann_green'):
        from . import solver
        value = getattr(solver, name)
    elif name == 'fixed_grid':
        from .grid import fixed_grid as value
    else:
        raise AttributeError(f'module {__name__!r} has no attribute {name!r}')
    globals()[name] = value
    return value
