"""Read and write the solver's NPZ impurity-problem format.

The format stores a real Nambu one-body matrix T in the order
[cluster up, cluster down-hole, bath up, bath down-hole], plus the on-site
Hubbard interactions as rows (cluster index, partner index, U). This is the
same ordering produced by PyQCM's write_impurity_problem for mixing=1, but no
PyQCM installation is needed here.
"""
import numpy as np

from .impurity import from_nambu


def nambu_matrix(imp):
    """T in the NPZ ordering [cluster up, cluster down-hole, bath up, bath down-hole]."""
    ns, nb, M = imp.ns, imp.nb, imp.M
    up = [p if p < ns else 2 * ns + (p - ns) for p in range(M)]
    dh = [ns + p if p < ns else 2 * ns + nb + (p - ns) for p in range(M)]
    T = np.zeros((2 * M, 2 * M), dtype=np.float64)
    T[np.ix_(up, up)] = imp.h_up
    T[np.ix_(dh, dh)] = -imp.h_dn.T
    T[np.ix_(up, dh)] = imp.delta
    T[np.ix_(dh, up)] = imp.delta.T
    return T


def write_problem_npz(path, imp):
    """Write an Impurity to an NPZ file accepted by read_problem_npz and gpu-ed-solve."""
    M = imp.M
    inter = np.array([[i, i + M, imp.U[i]] for i in range(imp.ns)], dtype=np.float64)
    arrays = dict(ns=imp.ns, nb=imp.nb, sites=np.asarray(imp.sites, dtype=np.int64),
                  T=nambu_matrix(imp), inter=inter)
    if imp.bath_labels is not None:
        arrays['bath_labels'] = np.asarray(imp.bath_labels, dtype=np.int64)
    np.savez(path, **arrays)


def read_problem_npz(path):
    """Read an NPZ impurity problem."""
    P = np.load(path)
    ns, nb = int(P['ns']), int(P['nb'])
    imp = from_nambu(ns, nb, [tuple(int(v) for v in x) for x in P['sites']], P['T'], P['inter'])
    if 'bath_labels' in P.files:
        imp.bath_labels = [int(x) for x in P['bath_labels']]
    return imp
