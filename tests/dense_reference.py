"""Independent dense reference used by the validation tests.

Jordan-Wigner matrices are built by Kronecker products in the site basis, without
point-group symmetry, and fully diagonalised. Green functions are explicit Lehmann sums.
This implementation shares nothing with the GPU code except the Impurity input.
"""
import numpy as np
import scipy.sparse as sp


def jw_operators(nmodes):
    a = sp.csr_matrix(np.array([[0., 1.], [0., 0.]]))      # annihilation on (|0>, |1>)
    Z = sp.csr_matrix(np.diag([1., -1.])); I = sp.identity(2, format='csr')
    ops = []
    for k in range(nmodes):
        f = [Z] * k + [a] + [I] * (nmodes - k - 1)
        m = f[0]
        for x in f[1:]:
            m = sp.kron(m, x, format='csr')
        ops.append(m)
    return ops


def solve(imp, freqs, zs=None):
    """Ground energy and Nambu cluster G at z = i*w for w in freqs, or at the complex zs if given."""
    M = imp.M; N = 2 * M
    c = jw_operators(N)                                  # mode p up = p, p down = M + p
    cd = [x.T.tocsr() for x in c]
    n = [cd[k] @ c[k] for k in range(N)]
    H = sp.csr_matrix((1 << N, 1 << N))
    for p in range(M):
        for q in range(M):
            if imp.h_up[p, q]:
                H = H + imp.h_up[p, q] * (cd[p] @ c[q])
            if imp.h_dn[p, q]:
                H = H + imp.h_dn[p, q] * (cd[M + p] @ c[M + q])
            if imp.delta[p, q]:
                P = cd[p] @ cd[M + q]
                H = H + imp.delta[p, q] * (P + P.T)
    for i in range(imp.ns):
        H = H + imp.U[i] * (n[i] @ n[M + i])
    nup = sum(n[:M]).diagonal(); ndn = sum(n[M:]).diagonal()
    Sz = np.rint(nup - ndn).astype(int)
    sec = {S: np.flatnonzero(Sz == S) for S in (-1, 0, 1)}
    eig = {}
    for S, idx in sec.items():
        Hs = H[idx][:, idx].toarray()
        if np.abs(Hs - Hs.T).max() > 1e-12:
            raise RuntimeError('dense Hamiltonian not symmetric')
        eig[S] = np.linalg.eigh(Hs)
    E0 = eig[0][0][0]
    if eig[0][0][1] - E0 < 1e-8:
        raise RuntimeError('degenerate ground state in the dense reference')
    gs = np.zeros(1 << N); gs[sec[0]] = eig[0][1][:, 0]
    ns = imp.ns
    Psi = [c[i] for i in range(ns)] + [cd[M + i] for i in range(ns)]     # (c_i,up ; c+_i,dn)
    Psid = [x.T.tocsr() for x in Psi]
    # particle: <n| Psi+_B |0> in S=+1 ; hole: <m| Psi_A |0> in S=-1
    Ep, Vp = eig[1]; Eh, Vh = eig[-1]
    P = np.array([Vp.T @ (x @ gs)[sec[1]] for x in Psid])               # (2ns, nstates)
    Q = np.array([Vh.T @ (x @ gs)[sec[-1]] for x in Psi])
    G = []
    for z in (zs if zs is not None else [1j * w for w in freqs]):
        G.append((P / (z - (Ep - E0))) @ P.T + (Q / (z + (Eh - E0))) @ Q.T)
    return E0, np.array(G)
