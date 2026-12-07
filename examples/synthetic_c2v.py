"""Small synthetic C2v-symmetric impurity used in examples and validation tests.

It is a test problem, not a fitted physical bath. Orbital 0..3 are cluster
sites; bath orbital 4+k is assigned C2v label k mod 4 and couples only within
that irrep. The site-basis matrices are obtained by rotating the cluster block
to the plaquette irrep basis and back.
"""
import numpy as np

from gpu_ed.basis import plaquette_patterns
from gpu_ed.impurity import Impurity


def synthetic_c2v_impurity(nb=1, U=1.5):
    if nb < 1:
        raise ValueError('nb must be positive')
    ns, M = 4, 4 + nb
    sites = [(0, 0, 0), (2, 0, 0), (0, 2, 0), (2, 2, 0)]
    phi = plaquette_patterns(sites)
    O = np.eye(M); O[:ns, :ns] = phi
    labels = list(range(4)) + [k % 4 for k in range(nb)]

    hm = np.zeros((M, M)); dm = np.zeros((M, M))
    epsc = np.array([-2.0, -0.4, 0.1, 0.8])
    dc = np.array([0.35, 0.12, 0.08, 0.04])
    for r in range(4):
        hm[r, r] = epsc[r]
        dm[r, r] = dc[r]
    for k in range(nb):
        q, r = ns + k, labels[ns + k]
        scale = 1.0 / (k + 1)
        hm[q, q] = 0.8 + 0.25 * k + 0.07 * r
        hm[r, q] = hm[q, r] = 0.65 * scale * (1.0 + 0.03 * r)
        dm[q, q] = 0.05 * scale
        dm[r, q] = dm[q, r] = 0.18 * scale * (1.0 + 0.02 * r)

    h = O @ hm @ O.T
    D = O @ dm @ O.T
    return Impurity(ns, nb, h, h.copy(), D, np.full(ns, U), sites,
                    bath_labels=labels[ns:])
