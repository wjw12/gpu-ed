"""Explicit sparse Hamiltonian of one sector (reference path; feasible up to ~1e7 states).

Matrix-free kernels for larger baths are checked against this builder.
"""
import numpy as np
import scipy.sparse as sp


def parity_below(s, a):
    """(-1)^(number of set bits of s below bit a)."""
    return 1 - 2 * (np.bitwise_count(s & ((1 << a) - 1)) & 1).astype(np.int64)


def hop(s, a, b):
    """c+_a c_b on single-spin strings s: (mask, new strings, sign)."""
    if a == b:
        m = ((s >> a) & 1) == 1
        return m, s, np.ones_like(s)
    m = (((s >> b) & 1) == 1) & (((s >> a) & 1) == 0)
    s1 = s ^ (1 << b)
    sg = parity_below(s, b) * parity_below(s1, a)
    return m, s1 | (1 << a), sg


def create(s, a):
    m = ((s >> a) & 1) == 0
    return m, s | (1 << a), parity_below(s, a)


def annihilate(s, a):
    m = ((s >> a) & 1) == 1
    return m, s ^ (1 << a), parity_below(s, a)


def build(model, sector, tol=1e-15):
    """Sparse CSR of H restricted to `sector` (rows = image state, columns = source state)."""
    U, D = sector.states()
    col = np.arange(sector.dim, dtype=np.int64)
    rows, cols, vals = [], [], []

    def add(m, U2, D2, v):
        if not m.any():
            return
        rows.append(sector.index(U2[m], D2[m])); cols.append(col[m]); vals.append(v[m])

    M = model.M
    for (A, spin) in ((model.h_up, 'up'), (model.h_dn, 'dn')):
        for a in range(M):
            for b in range(M):
                h = A[a, b]
                if abs(h) <= tol:
                    continue
                if spin == 'up':
                    m, U2, sg = hop(U, a, b); add(m, U2, D, h * sg)
                else:
                    m, D2, sg = hop(D, a, b); add(m, U, D2, h * sg)
    nu = np.bitwise_count(U).astype(np.int64)
    for a in range(M):
        for b in range(M):
            g = model.D[a, b]
            if abs(g) <= tol:
                continue
            # c+_a,up c+_b,dn |u,d> = (-1)^{|u|} (-1)^{#u<a} (-1)^{#d<b} |u+a, d+b>
            mu_, U2, su = create(U, a)
            md, D2, sd = create(D, b)
            m = mu_ & md
            v = g * su * sd * (1 - 2 * (nu & 1))
            if m.any():
                r = sector.index(U2[m], D2[m]); c = col[m]
                rows += [r, c]; cols += [c, r]; vals += [v[m], v[m]]
    for a, b, c_, d, w in model.W:
        mu_, U2, su = hop(U, a, b)
        md, D2, sd = hop(D, c_, d)
        m = mu_ & md
        add(m, U2, D2, w * su * sd)
    r = np.concatenate(rows); c = np.concatenate(cols); v = np.concatenate(vals).astype(np.float64)
    H = sp.csr_matrix((v, (r, c)), shape=(sector.dim, sector.dim))
    H.sum_duplicates(); H.eliminate_zeros()
    asym = abs(H - H.T).max() if H.nnz else 0.0
    if asym > 1e-12:
        raise RuntimeError(f'Hamiltonian not symmetric: {asym:.3g}')
    return H


def apply_operator(vec, src, dst, kind, spin, a):
    """Apply c+_a or c_a (spin 'up' or 'dn') to a vector of sector src; returns vector of sector dst."""
    U, D = src.states()
    nu = np.bitwise_count(U).astype(np.int64)
    if spin == 'up':
        m, U2, sg = (create if kind == 'c+' else annihilate)(U, a); D2 = D
    else:
        m, D2, sg = (create if kind == 'c+' else annihilate)(D, a); U2 = U
        sg = sg * (1 - 2 * (nu & 1))          # move the down operator past the up string
    out = np.zeros(dst.dim)
    out[dst.index(U2[m], D2[m])] = vec[m] * sg[m]
    return out
