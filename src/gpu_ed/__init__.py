"""GPU exact-diagonalisation impurity solver for real singlet-Nambu plaquette problems."""

from .impurity import Impurity, extend_bath, from_nambu, read_pyqcm

__version__ = '0.1.0'
__all__ = [
    'Impurity', 'extend_bath', 'from_nambu', 'read_pyqcm',
    'read_problem_npz', 'write_problem_npz', 'Solver', 'lehmann_green',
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
    else:
        raise AttributeError(f'module {__name__!r} has no attribute {name!r}')
    globals()[name] = value
    return value
