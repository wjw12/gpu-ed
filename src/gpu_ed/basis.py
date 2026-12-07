"""C2v irrep basis for a 2x2 cluster plus bath, and Sz/irrep sector indexing.

The four cluster sites are rotated to the plaquette's C2v irreps (labels 0..3 in Z2 x Z2:
bit 0 odd under the x mirror, bit 1 odd under the y mirror). Every orbital then carries a
label and a Fock state's irrep is the XOR of the labels of its occupied orbitals, for
each spin. A sector is (S, R): S = n_up - n_dn, R = L_up XOR L_dn.

Fock state ordering: |u, d> = prod_{a in u, ascending} c+_a,up  prod_{b in d, ascending} c+_b,dn |0>.
"""
import numpy as np


def plaquette_patterns(sites):
    xs = np.array([s[0] for s in sites], float); ys = np.array([s[1] for s in sites], float)
    if len(sites) != 4:
        raise ValueError('C2v basis implemented for a 2x2 cluster only')
    x = (xs - xs.min()) / (xs.max() - xs.min()); y = (ys - ys.min()) / (ys.max() - ys.min())
    if not (set(np.round(x, 9)) == {0, 1} and set(np.round(y, 9)) == {0, 1}):
        raise ValueError('cluster sites do not form a 2x2 square')
    v = np.array([[(-1) ** (int((l & 1) * x[i]) + int(((l >> 1) & 1) * y[i])) for l in range(4)] for i in range(4)], float)
    return v / 2.0                                   # phi[i, l], orthogonal


class IrrepModel:
    """Impurity rotated to the irrep basis: one-body h_up, h_dn, pairing D, two-body W on cluster MOs."""

    def __init__(self, imp, tol=1e-10):
        ns, M = imp.ns, imp.M
        phi = plaquette_patterns(imp.sites)
        O = np.eye(M); O[:ns, :ns] = phi
        labels = list(range(4))
        given = imp.bath_labels or [None] * imp.nb
        for k, q in enumerate(range(ns, M)):
            if given[k] is not None:
                labels.append(int(given[k])); continue
            c = imp.h_up[:ns, q] + imp.h_dn[:ns, q] + imp.delta[:ns, q] + imp.delta[q, :ns]
            proj = phi.T @ c
            if np.abs(proj).max() < 1e-14:
                raise ValueError(f'bath orbital {q} is decoupled: give its label')
            labels.append(int(np.argmax(np.abs(proj))))
        self.labels = np.array(labels, dtype=np.int64)
        self.M, self.ns, self.O = M, ns, O
        self.h_up = O.T @ imp.h_up @ O
        self.h_dn = O.T @ imp.h_dn @ O
        self.D = O.T @ imp.delta @ O
        L = self.labels
        mism = L[:, None] != L[None, :]
        for name, A in (('h_up', self.h_up), ('h_dn', self.h_dn), ('Delta', self.D)):
            bad = np.abs(A[mism]).max(initial=0.0)
            if bad > tol:
                raise ValueError(f'{name} breaks C2v (largest cross-irrep element {bad:.3g})')
            A[mism] = 0.0
        W = np.einsum('i,ia,ib,ic,id->abcd', imp.U, phi, phi, phi, phi)
        self.W = [(a, b, c, d, W[a, b, c, d]) for a in range(4) for b in range(4) for c in range(4) for d in range(4)
                  if abs(W[a, b, c, d]) > 1e-14]
        for a, b, c, d, w in self.W:
            if L[a] ^ L[b] ^ L[c] ^ L[d]:
                raise ValueError('two-body term breaks C2v')
        self.U = imp.U


class Basis:
    """Rank tables over all 2^M single-spin strings, by class (n, L)."""

    def __init__(self, labels):
        M = len(labels); self.M = M
        s = np.arange(1 << M, dtype=np.int64)
        self.n_of = np.bitwise_count(s).astype(np.int64)
        L = np.zeros_like(s)
        for a, l in enumerate(labels):
            L ^= ((s >> a) & 1) * int(l)
        self.L_of = L
        self.count = np.zeros((M + 1, 4), dtype=np.int64)
        self.rank = np.zeros(1 << M, dtype=np.int64)
        self.members = {}
        for n in range(M + 1):
            for l in range(4):
                mem = s[(self.n_of == n) & (L == l)]
                self.members[(n, l)] = mem
                self.count[n, l] = len(mem)
                self.rank[mem] = np.arange(len(mem))


class Sector:
    def __init__(self, basis, S, R):
        self.basis, self.S, self.R = basis, S, R
        M = basis.M
        self.off = -np.ones((M + 1, 4), dtype=np.int64)
        self.blocks = []
        off = 0
        for nu in range(M + 1):
            nd = nu - S
            if not 0 <= nd <= M:
                continue
            for lu in range(4):
                ld = lu ^ R
                su, sd = basis.count[nu, lu], basis.count[nd, ld]
                if su == 0 or sd == 0:
                    continue
                self.off[nu, lu] = off
                self.blocks.append((nu, lu, nd, ld, off, su, sd))
                off += su * sd
        self.dim = off

    def index(self, U, D):
        b = self.basis
        nu, lu = b.n_of[U], b.L_of[U]
        nd, ld = nu - self.S, lu ^ self.R
        return self.off[nu, lu] + b.rank[U] * b.count[nd, ld] + b.rank[D]

    def states(self):
        b = self.basis
        Us, Ds = [], []
        for nu, lu, nd, ld, off, su, sd in self.blocks:
            u = b.members[(nu, lu)]; d = b.members[(nd, ld)]
            Us.append(np.repeat(u, sd)); Ds.append(np.tile(d, su))
        return np.concatenate(Us), np.concatenate(Ds)
