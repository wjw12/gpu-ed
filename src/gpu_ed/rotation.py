"""Local, real singlet Bogoliubov rotations of bath orbitals, leaving the cluster fixed."""
import numpy as np
from .impurity import Impurity


def rotate_bath(imp):
    """Return an equivalent impurity and the constant to add to its energies.

    Align each proportional pair of normal and anomalous cluster-coupling
    columns. A bath with independent coupling directions stays in its input
    basis. Transform the full bath block as well as its couplings.
    """
    if not np.array_equal(imp.h_up, imp.h_dn) or not np.array_equal(imp.delta, imp.delta.T):
        raise ValueError('a real spin-symmetric singlet impurity is required')
    m = imp.M
    rotation = np.eye(2*m)
    for b in range(imp.ns, m):
        hop = imp.h_up[:imp.ns, b]
        pair = imp.delta[:imp.ns, b]
        if not np.any(pair):
            continue
        norm = np.linalg.norm(hop)
        if norm == 0:
            c, s = 0., 1.
        else:
            direction = hop/norm
            projection = direction @ pair
            if np.linalg.norm(pair - projection*direction) > 1e-13*np.linalg.norm(pair):
                continue
            amplitude = np.hypot(norm, projection)
            c, s = norm/amplitude, projection/amplitude
        which = [b, b+m]
        rotation[np.ix_(which, which)] = [[c, -s], [s, c]]
    transformed = rotation.T @ imp.nambu() @ rotation
    # A singlet rotation preserves h_up=h_down and Delta=Delta.T exactly.
    # Average roundoff partners so the downstream symmetry checks stay exact.
    h = (transformed[:m, :m] - transformed[m:, m:].T)/2
    h = (h + h.T)/2
    delta = (transformed[:m, m:] + transformed[:m, m:].T)/2
    from .basis import IrrepModel
    labels = list(map(int, IrrepModel(imp).labels[imp.ns:]))
    rotated = Impurity(imp.ns, imp.nb, h, h.copy(), delta, imp.U, imp.sites, labels)
    return rotated, float(np.trace(imp.h_dn) - np.trace(h))
