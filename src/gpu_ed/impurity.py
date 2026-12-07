"""Impurity problem in the site basis: h_up, h_dn, pairing Delta, Hubbard U on cluster sites.

H = sum_pq h_up[p,q] c+_p,up c_q,up + sum_pq h_dn[p,q] c+_p,dn c_q,dn
    + sum_pq (Delta[p,q] c+_p,up c+_q,dn + h.c.) + sum_i U[i] n_i,up n_i,dn

Orbitals 0..ns-1 are cluster sites, ns..ns+nb-1 bath orbitals. All matrices real.
No constant is dropped: the ground energy is <H>.
"""
from dataclasses import dataclass, field
import numpy as np


@dataclass
class Impurity:
    ns: int
    nb: int
    h_up: np.ndarray
    h_dn: np.ndarray
    delta: np.ndarray
    U: np.ndarray                                   # length ns
    sites: list = field(default_factory=list)       # cluster site positions (x, y, z)
    bath_labels: list = None                        # optional C2v labels for bath orbitals

    @property
    def M(self):
        return self.ns + self.nb

    def nambu(self):
        """Nambu matrix T with Psi = (c_up, c+_dn): H(U=0) = Psi+ T Psi + Tr h_dn."""
        return np.block([[self.h_up, self.delta], [self.delta.T, -self.h_dn.T]])


def read_pyqcm(path):
    """Read PyQCM's write_impurity_problem file (mixing 1: Nambu, Sz conserved).

    PyQCM's Nambu order is [cluster up, cluster down-hole, bath up, bath down-hole].
    """
    lines = [l.rstrip('\n') for l in open(path)]
    head = {}
    i = 0
    while ':' in lines[i] and lines[i].split(':')[0] in ('n_sites', 'n_bath', 'mixing'):
        k, v = lines[i].split(':'); head[k.strip()] = int(v); i += 1
    ns, nb, mixing = head['n_sites'], head['n_bath'], head['mixing']
    if mixing != 1:
        raise ValueError(f'mixing {mixing} not handled (expected 1: anomalous, Sz conserved)')
    assert lines[i].startswith('sites'); i += 1
    sites = []
    for _ in range(ns):
        sites.append(tuple(int(x) for x in lines[i].split())); i += 1
    assert lines[i].startswith('tij'); i += 1
    n = 2 * (ns + nb)
    T = np.array([[float(x) for x in lines[i + r].split()] for r in range(n)]); i += n
    assert lines[i].startswith('interactions'); i += 1
    inter = []
    while i < len(lines) and lines[i].strip():
        a, b, v = lines[i].split(); inter.append((int(a), int(b), float(v))); i += 1
    return from_nambu(ns, nb, sites, T, inter)


def from_nambu(ns, nb, sites, T, inter):
    """Impurity from PyQCM's Nambu matrix (order [cluster up, cluster down-hole, bath up, bath
    down-hole]) and its interaction list (i, j, U), as in write_impurity_problem."""
    if np.any(np.imag(T) != 0):
        raise ValueError('complex hopping or pairing is unsupported')
    if ns != 4 or nb < 0 or np.shape(T) != (2*(ns + nb),) * 2 or not np.isfinite(T).all():
        raise ValueError('expected a finite plaquette Nambu matrix of dimension 2*(ns+nb)')
    T = np.asarray(np.real(T), float)
    if np.abs(T - T.T).max() > 1e-12:
        raise ValueError('Nambu matrix is not symmetric')
    M = ns + nb
    up = [p if p < ns else 2 * ns + (p - ns) for p in range(M)]
    dh = [ns + p if p < ns else 2 * ns + nb + (p - ns) for p in range(M)]
    h_up = T[np.ix_(up, up)]
    h_dn = -T[np.ix_(dh, dh)].T
    delta = T[np.ix_(up, dh)]
    U = np.zeros(ns)
    for a, b, v in inter:
        if not np.isfinite([a, b, v]).all() or a != int(a) or b != int(b):
            raise ValueError('invalid interaction triple')
        a, b, v = int(a), int(b), float(v)
        if not (0 <= a < ns and b == a + M):
            raise ValueError(f'interaction ({a},{b}) is not on-site Hubbard on a cluster site')
        U[a] += v
    return Impurity(ns, nb, h_up, h_dn, delta, U, sites)


def extend_bath(imp, levels, labels):
    """Add decoupled bath orbitals (zero hybridisation and pairing) with given levels and C2v labels."""
    k = len(levels)
    M, M2 = imp.M, imp.M + k
    def grow(A, diag=None):
        B = np.zeros((M2, M2)); B[:M, :M] = A
        if diag is not None:
            B[M:, M:] = np.diag(diag)
        return B
    base = imp.bath_labels if imp.bath_labels is not None else [None] * imp.nb
    return Impurity(imp.ns, imp.nb + k, grow(imp.h_up, levels), grow(imp.h_dn, levels), grow(imp.delta),
                    imp.U.copy(), list(imp.sites), list(base) + list(labels))
