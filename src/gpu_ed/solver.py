"""Ground state (Lanczos) and Nambu cluster Green function (continued fractions) on the GPU.

`matvec` is any function y = H x on CuPy vectors, so the explicit sparse matrix and the
matrix-free kernels share this code.
"""
import math, time
import numpy as np
import cupy as cp
import cupyx.scipy.sparse as csp

from .basis import IrrepModel, Basis, Sector
from . import hamiltonian as ham


def sparse_matvec(H):
    Hg = csp.csr_matrix(H)
    return (lambda x: Hg @ x), Hg


def lanczos_ground(matvec, dim, tol=1e-12, maxit=600, seed=7):
    """Lowest eigenpair with full reorthogonalisation (vectors kept on the GPU)."""
    rng = np.random.default_rng(seed)
    V = cp.empty((maxit + 1, dim))
    v = cp.asarray(rng.standard_normal(dim)); V[0] = v / cp.linalg.norm(v)
    alphas, betas = [], []
    E_old = None
    for k in range(maxit):
        w = matvec(V[k])
        a = float(cp.dot(V[k], w)); alphas.append(a)
        w -= a * V[k]
        if k > 0:
            w -= betas[-1] * V[k - 1]
        Vm = V[:k + 1]                         # full reorthogonalisation, twice
        for _ in range(2):
            w -= Vm.T @ (Vm @ w)
        b = float(cp.linalg.norm(w))
        Tm = np.diag(alphas) + np.diag(betas, 1) + np.diag(betas, -1)
        ev, evec = np.linalg.eigh(Tm)
        resid = abs(b * evec[-1, 0])
        if (E_old is not None and abs(ev[0] - E_old) < tol and resid < 1e-8) or b < 1e-14:
            break
        E_old = ev[0]
        betas.append(b); V[k + 1] = w / b
    Vm = V[:len(alphas)]
    psi = Vm.T @ cp.asarray(evec[:, 0]); psi /= cp.linalg.norm(psi)
    del V, Vm
    r = float(cp.linalg.norm(matvec(psi) - ev[0] * psi))
    return dict(E0=float(ev[0]), E1=float(ev[1]) if len(ev) > 1 else None, psi=psi,
                iterations=len(alphas), residual=r, converged=bool(r < 1e-8))


def lanczos_ground_lowmem(matvec, dim, tol=1e-12, rtol=1e-10, maxit=1500, seed=7):
    """Lowest eigenpair by two-pass Lanczos without reorthogonalisation (four vectors in memory).

    Pass 1 keeps only the tridiagonal coefficients; pass 2 regenerates the same vectors and
    accumulates the Ritz vector. The lowest Ritz value converges before ghosts appear."""
    def start():
        v = cp.random.RandomState(seed).standard_normal(dim); return v / cp.linalg.norm(v)
    alphas, betas = [], []
    v_prev, v = None, start()
    E_old = None
    for k in range(maxit):
        w = matvec(v)
        a = float(cp.dot(v, w)); alphas.append(a)
        w -= a * v
        if k > 0:
            w -= betas[-1] * v_prev
        b = float(cp.linalg.norm(w))
        if k % 5 == 4 or b < 1e-14:
            ev, evec = np.linalg.eigh(np.diag(alphas) + np.diag(betas, 1) + np.diag(betas, -1))
            resid = abs(b * evec[-1, 0])          # Ritz residual estimate of the lowest pair
            if (E_old is not None and abs(ev[0] - E_old) < tol and resid < rtol) or b < 1e-14:
                break
            E_old = ev[0]
        betas.append(b); v_prev, v = v, w / b
    del w
    Tm = np.diag(alphas) + np.diag(betas[:len(alphas) - 1], 1) + np.diag(betas[:len(alphas) - 1], -1)
    ev, evec = np.linalg.eigh(Tm); s = evec[:, 0]
    v_prev, v = None, start()
    psi = s[0] * v
    for k in range(len(alphas) - 1):
        w = matvec(v) - alphas[k] * v
        if k > 0:
            w -= betas[k - 1] * v_prev
        v_prev, v = v, w / betas[k]
        psi += s[k + 1] * v
    v_prev = v = w = None                    # w is unset when the sector has one state
    psi /= cp.linalg.norm(psi)
    r = float(cp.linalg.norm(matvec(psi) - ev[0] * psi))
    return dict(E0=float(ev[0]), E1=second_ritz(alphas, betas[:len(alphas) - 1], ev), psi=psi,
                iterations=len(alphas), residual=r, converged=bool(r < 1e-8))


def second_ritz(alphas, betas, ev, tol=1e-11):
    """Lowest Ritz value above E0 that is neither a copy of E0 (within tol * ||T||) nor spurious,
    by the Cullum-Willoughby test:
    - a numerically multiple Ritz value (copies within tol * ||T||) is a converged true level;
    - a simple one is spurious if it is also an eigenvalue of T with its first row and column
      removed, to rounding: within 10 * eps * m * ||T||.
    A genuine level's distance from that reduced spectrum falls like its squared overlap with the
    start vector, about 1/dim for a random start, so a threshold tied to |E0| discards true levels
    at large dimension; without the multiplicity rule, long runs lose E1 to its own
    ghost copies.
    Resolution: a true level closer than tol * ||T|| to E0 is taken for a copy of E0 and not
    reported. The window scales with ||T||, not |E0|, because copies agree to rounding of ||T||."""
    if len(alphas) < 3:                       # too short for ghosts: the second Ritz value as it is
        return float(ev[1]) if len(ev) > 1 else None
    sub =np.linalg.eigvalsh(np.diag(alphas[1:]) + np.diag(betas[1:], 1) + np.diag(betas[1:], -1))
    norm = float(np.abs(ev).max())
    same = tol * max(1.0, norm)                # copies agree to rounding of ||T||, not of |E0|
    spurious = 10 * np.finfo(float).eps * len(alphas) * norm
    for i in range(1, len(ev)):
        e = ev[i]
        if e - ev[0] < same:
            continue                          # copy of the ground state
        if (i + 1 < len(ev) and ev[i + 1] - e < same) or e - ev[i - 1] < same:
            return float(e)                   # multiple: converged true level
        if np.abs(sub - e).min() < spurious:
            continue                          # simple and spurious
        return float(e)
    return None


def cf_coefficients(matvec, v, nmax=400, check=None, tol=1e-13):
    """Lanczos tridiagonalisation from v without reorthogonalisation; stops when the
    continued fraction at the check points no longer changes."""
    b0 = float(cp.linalg.norm(v))
    if b0 == 0:
        return dict(b0sq=0.0, a=[], b=[])
    q_prev = cp.zeros_like(v); q = v / b0
    a, b = [], []
    last = None
    for n in range(nmax):
        w = matvec(q)
        an = float(cp.dot(q, w)); a.append(an)
        w -= an * q
        if n > 0:
            w -= b[-1] * q_prev
        bn = float(cp.linalg.norm(w))
        if check is not None and (n % 5 == 4 or bn < 1e-12):
            g = np.array([cf_eval(b0 * b0, a, b, z) for z in check])
            if last is not None and np.abs(g - last).max() <= tol * np.abs(g).max():
                break
            last = g
        if bn < 1e-12:
            break
        b.append(bn); q_prev, q = q, w / bn
    return dict(b0sq=b0 * b0, a=a, b=b[:len(a) - 1], converged=len(a) < nmax)


def _qr2(W, thr):
    """QR with column pivoting of at most two CuPy vectors, in place; Gram-Schmidt applied twice.
    Returns (Q, B) with W[:, b] = sum_i Q[i] B[i, b] up to dropped directions of norm <= thr."""
    p = len(W)
    norms = [float(cp.linalg.norm(w)) for w in W]
    order = sorted(range(p), key=lambda i: -norms[i])
    Q, B = [], np.zeros((p, p))
    for col in order:
        w = W[col]
        for i, q in enumerate(Q):
            for _ in range(2):
                c = float(cp.dot(q, w)); w -= c * q; B[i, col] += c
        nrm = float(cp.linalg.norm(w))
        if nrm > thr:
            w /= nrm; B[len(Q), col] = nrm; Q.append(w)
    return Q, B[:len(Q)]


def band_lanczos(matvec, V, nmax=600, check=None, tol=1e-10, every=10, defl=1e-10):
    """Block Lanczos from the vectors V (consumed), without reorthogonalisation between blocks.

    Lehmann form of <v_A|(z - H)^-1|v_B>: Ritz values lam (n,) and weights q (n, len(V)),
    <v_A|(z - H)^-1|v_B> = sum_k q[k, A] q[k, B] / (z - lam[k]). Stops when the function at the
    check points (complex resolvent arguments) changes by <= tol * max|G| between two tests
    `every` steps apart, when the Krylov space is exhausted, or at nmax (converged = False)."""
    p_in = len(V)
    norm0 = max(float(cp.linalg.norm(v)) for v in V)
    if norm0 == 0:
        return dict(lam=np.zeros(0), q=np.zeros((0, p_in)), steps=0, converged=True, exhausted=True)
    Q, B0 = _qr2(V, defl * norm0)
    A_blocks, B_blocks = [], []            # B_blocks[j]: (p_{j+1}, p_j), Q_{j+1} B = residual of step j
    Q_prev, last, scale = None, None, 1.0
    converged = exhausted = False
    steps = 0
    lam = qk = None

    def lehmann():
        sizes = [a.shape[0] for a in A_blocks]
        off = np.concatenate([[0], np.cumsum(sizes)])
        T = np.zeros((off[-1], off[-1]))
        for j, a in enumerate(A_blocks):
            T[off[j]:off[j + 1], off[j]:off[j + 1]] = a
            if j + 1 < len(A_blocks):
                b = B_blocks[j]
                T[off[j + 1]:off[j + 2], off[j]:off[j + 1]] = b
                T[off[j]:off[j + 1], off[j + 1]:off[j + 2]] = b.T
        if len(T) > 1500:
            ev, U = (cp.asnumpy(x) for x in cp.linalg.eigh(cp.asarray(T)))
        else:
            ev, U = np.linalg.eigh(T)
        return ev, U[:B0.shape[0], :].T @ B0

    for j in range(nmax):
        HQ = [matvec(q) for q in Q]
        A = np.array([[float(cp.dot(Q[i], HQ[k])) for k in range(len(Q))] for i in range(len(Q))])
        A = (A + A.T) / 2
        for k in range(len(Q)):
            w = HQ[k]
            for i in range(len(Q)):
                w -= A[i, k] * Q[i]
            if Q_prev is not None:
                Bj = B_blocks[-1]
                for i in range(len(Q_prev)):
                    w -= Bj[k, i] * Q_prev[i]
        for k in range(len(Q)):                # local reorthogonalisation against the current block
            for i in range(len(Q)):
                c = float(cp.dot(Q[i], HQ[k])); HQ[k] -= c * Q[i]
        A_blocks.append(A); steps = j + 1
        scale = max(scale, np.abs(np.linalg.eigvalsh(A)).max())
        Q_next, Bn = _qr2(HQ, defl * scale)
        del HQ
        exhausted = len(Q_next) == 0
        if check is not None and (steps % every == 0 or exhausted or steps == nmax):
            lam, qk = lehmann()
            g = np.array([(qk.T / (z - lam)) @ qk for z in check])
            if last is not None and np.abs(g - last).max() <= tol * np.abs(g).max():
                converged = True
            last = g
        if converged or exhausted:
            break
        B_blocks.append(Bn)
        Q_prev, Q = Q, Q_next
    del Q, Q_prev
    if lam is None or len(lam) != sum(a.shape[0] for a in A_blocks):
        lam, qk = lehmann()
    return dict(lam=lam, q=qk, steps=steps, converged=bool(converged or exhausted), exhausted=exhausted)


_BK = r"""
extern "C" __global__ void bupd(double* w, const double* q, const double* qp, const double* c1, const double* c2,
                                long long n, int p, int pp) {
    // w[i, k] -= sum_l q[i, l] c1[l, k] + sum_m qp[i, m] c2[m, k]   (rows interleaved, in place)
    long long i = (long long)blockIdx.x * blockDim.x + threadIdx.x;
    if (i >= n) return;
    double ql[2], qm[2];
    for (int l = 0; l < p; ++l) ql[l] = q[i * p + l];
    for (int m = 0; m < pp; ++m) qm[m] = qp[i * pp + m];
    for (int k = 0; k < p; ++k) {
        double s = 0.0;
        for (int l = 0; l < p; ++l) s += ql[l] * c1[l * p + k];
        for (int m = 0; m < pp; ++m) s += qm[m] * c2[m * p + k];
        w[i * p + k] -= s;
    }
}
extern "C" __global__ void bgram(const double* a, const double* b, double* part, long long n, int p, int q) {
    // part[block, l * q + k] = sum over this block's rows of a[i, l] b[i, k]   (p, q <= 2)
    __shared__ double red[4][256];
    double s[4] = {0.0, 0.0, 0.0, 0.0};
    for (long long i = (long long)blockIdx.x * blockDim.x + threadIdx.x; i < n; i += (long long)gridDim.x * blockDim.x)
        for (int l = 0; l < p; ++l) { const double al = a[i * p + l]; for (int k = 0; k < q; ++k) s[l * q + k] += al * b[i * q + k]; }
    for (int m = 0; m < 4; ++m) red[m][threadIdx.x] = s[m];
    __syncthreads();
    for (int h = blockDim.x / 2; h > 0; h >>= 1) {
        if (threadIdx.x < h) for (int m = 0; m < 4; ++m) red[m][threadIdx.x] += red[m][threadIdx.x + h];
        __syncthreads();
    }
    if (threadIdx.x == 0) for (int m = 0; m < p * q; ++m) part[blockIdx.x * p * q + m] = red[m][0];
}
extern "C" __global__ void bupd_gram(double* w, const double* q, const double* qp, const double* c1, const double* c2,
                                     long long n, int p, int pp, int mode, double* part) {
    // bupd, then part[block, l * p + k] = sum over this block's rows of a[i, l] w_new[i, k], with a = q (mode 0)
    // or a = w_new (mode 1). Same grid-stride order and reduction as bgram: the result equals bgram on the new w.
    __shared__ double red[4][256];
    double s[4] = {0.0, 0.0, 0.0, 0.0};
    for (long long i = (long long)blockIdx.x * blockDim.x + threadIdx.x; i < n; i += (long long)gridDim.x * blockDim.x) {
        double ql[2], qm[2], wn[2];
        for (int l = 0; l < p; ++l) ql[l] = q[i * p + l];
        for (int m = 0; m < pp; ++m) qm[m] = qp[i * pp + m];
        for (int k = 0; k < p; ++k) {
            double t = 0.0;
            for (int l = 0; l < p; ++l) t += ql[l] * c1[l * p + k];
            for (int m = 0; m < pp; ++m) t += qm[m] * c2[m * p + k];
            wn[k] = w[i * p + k] - t;
            w[i * p + k] = wn[k];
        }
        for (int l = 0; l < p; ++l) { const double al = mode ? wn[l] : ql[l]; for (int k = 0; k < p; ++k) s[l * p + k] += al * wn[k]; }
    }
    for (int m = 0; m < 4; ++m) red[m][threadIdx.x] = s[m];
    __syncthreads();
    for (int h = blockDim.x / 2; h > 0; h >>= 1) {
        if (threadIdx.x < h) for (int m = 0; m < 4; ++m) red[m][threadIdx.x] += red[m][threadIdx.x + h];
        __syncthreads();
    }
    if (threadIdx.x == 0) for (int m = 0; m < p * p; ++m) part[blockIdx.x * p * p + m] = red[m][0];
}
extern "C" __global__ void btrans_gram(double* w, const double* r, long long n, int p, double* part) {
    // btrans, then part = this block's share of w_new^T w_new (bgram order)
    __shared__ double red[4][256];
    double s[4] = {0.0, 0.0, 0.0, 0.0};
    for (long long i = (long long)blockIdx.x * blockDim.x + threadIdx.x; i < n; i += (long long)gridDim.x * blockDim.x) {
        double a[2], wn[2];
        for (int l = 0; l < p; ++l) a[l] = w[i * p + l];
        for (int k = 0; k < p; ++k) {
            double t = 0.0;
            for (int l = 0; l < p; ++l) t += a[l] * r[l * p + k];
            wn[k] = t;
            w[i * p + k] = t;
        }
        for (int l = 0; l < p; ++l) { const double al = wn[l]; for (int k = 0; k < p; ++k) s[l * p + k] += al * wn[k]; }
    }
    for (int m = 0; m < 4; ++m) red[m][threadIdx.x] = s[m];
    __syncthreads();
    for (int h = blockDim.x / 2; h > 0; h >>= 1) {
        if (threadIdx.x < h) for (int m = 0; m < 4; ++m) red[m][threadIdx.x] += red[m][threadIdx.x + h];
        __syncthreads();
    }
    if (threadIdx.x == 0) for (int m = 0; m < p * p; ++m) part[blockIdx.x * p * p + m] = red[m][0];
}
extern "C" __global__ void lupd(const double* y, const double* wk, double* wm, long long n, double ac, double bc,
                                double* part) {
    // Lanczos update of lanczos_ground_fused, pass 1: wm <- (y - ac wk) - bc wm, in place, and this block's
    // share of |wm_new|^2 (bgram's order). Explicit rounding intrinsics: the expression must equal the one in
    // fast.py's hmul_body MODE 3 bit for bit (no contraction to fma).
    __shared__ double red[256];
    double s = 0.0;
    for (long long i = (long long)blockIdx.x * blockDim.x + threadIdx.x; i < n; i += (long long)gridDim.x * blockDim.x) {
        double t = __dsub_rn(y[i], __dmul_rn(ac, wk[i]));
        t = __dsub_rn(t, __dmul_rn(bc, wm[i]));
        wm[i] = t;
        s += t * t;
    }
    red[threadIdx.x] = s;
    __syncthreads();
    for (int h = blockDim.x / 2; h > 0; h >>= 1) {
        if (threadIdx.x < h) red[threadIdx.x] += red[threadIdx.x + h];
        __syncthreads();
    }
    if (threadIdx.x == 0) part[blockIdx.x] = red[0];
}
extern "C" __global__ void btrans(double* w, const double* r, long long n, int p) {
    // w[i, :] = w[i, :] @ r   (p x p, in place)
    long long i = (long long)blockIdx.x * blockDim.x + threadIdx.x;
    if (i >= n) return;
    double a[2];
    for (int l = 0; l < p; ++l) a[l] = w[i * p + l];
    for (int k = 0; k < p; ++k) {
        double s = 0.0;
        for (int l = 0; l < p; ++l) s += a[l] * r[l * p + k];
        w[i * p + k] = s;
    }
}
"""
_bmod = None


def _bk(name):
    global _bmod
    if _bmod is None:
        _bmod = cp.RawModule(code=_BK)
    return _bmod.get_function(name)


_grids = {}


_SAME_ORDER = ('bgram', 'bupd_gram', 'btrans_gram')   # one grid: fused and unfused Gram sums in one order


def _grid(name, threads=256):
    """Blocks of the grid-stride reduction kernel `name`: one full wave on the current device (its SM
    count times the kernel's occupancy at `threads` threads per block). Fixed for a given device and
    build, so the summation order of every reduction is too. The Gram kernels in _SAME_ORDER share
    the smallest of their grids, so the fused band step forms its sums exactly as `_gram` does."""
    dev = cp.cuda.Device()
    key = (dev.id, name)
    if key not in _grids:
        from cupy.cuda import driver
        names = _SAME_ORDER if name in _SAME_ORDER else (name,)
        per_sm = min(driver.occupancyMaxActiveBlocksPerMultiprocessor(_bk(m).kernel.ptr, threads, 0) for m in names)
        _grids[key] = max(1, per_sm) * dev.attributes['MultiProcessorCount']
    return _grids[key]


def _gram(A, B):
    """A^T B for interleaved (n, p) and (n, q) blocks, p, q <= 2: one pass, fixed summation order."""
    n, p = A.shape; q = B.shape[1]
    g = _grid('bgram')
    part = cp.empty(g * p * q)
    _bk('bgram')((g,), (256,), (A, B, part, np.int64(n), np.int32(p), np.int32(q)))
    return cp.asnumpy(part).reshape(g, p, q).sum(axis=0)


def _lupd(y, wk, wm, ac, bc):
    """wm <- (y - ac wk) - bc wm in place; returns |wm_new|^2 (one pass, fixed order)."""
    g = _grid('lupd')
    part = cp.empty(g)
    _bk('lupd')((g,), (256,), (y, wk, wm, np.int64(y.size), np.float64(ac), np.float64(bc), part))
    return float(cp.asnumpy(part).sum())


def _bupd(W, Q, C1, Qp=None, C2=None):
    n, p = W.shape
    pp = 0 if Qp is None else Qp.shape[1]
    _bk('bupd')(((n + 255) // 256,), (256,), (W, Q, Qp if Qp is not None else Q, cp.asarray(np.ascontiguousarray(C1)),
                                              cp.asarray(np.ascontiguousarray(C2 if C2 is not None else np.zeros((1, p)))),
                                              np.int64(n), np.int32(p), np.int32(pp)))


def _bupd_gram(W, Q, C1, Qp=None, C2=None, mode=0):
    """_bupd, returning Q^T W_new (mode 0) or W_new^T W_new (mode 1) from the same pass."""
    n, p = W.shape
    pp = 0 if Qp is None else Qp.shape[1]
    g = _grid('bupd_gram')
    part = cp.empty(g * p * p)
    _bk('bupd_gram')((g,), (256,), (W, Q, Qp if Qp is not None else Q, cp.asarray(np.ascontiguousarray(C1)),
                                    cp.asarray(np.ascontiguousarray(C2 if C2 is not None else np.zeros((1, p)))),
                                    np.int64(n), np.int32(p), np.int32(pp), np.int32(mode), part))
    return cp.asnumpy(part).reshape(g, p, p).sum(axis=0)


def _orth_block(W, thr, G=None, fused=False, skip=None):
    """Columns of W (dim, p <= 2) orthonormalised: returns (Q, B, passes) with W = Q B up to dropped
    directions of norm <= thr (Q is None when every direction is dropped). Cholesky QR twice,
    in place, when well conditioned (passes = 2); pivoted Gram-Schmidt otherwise (passes = 0).
    G: W^T W if already known; fused: the second Gram comes from the first transformation's pass
    (same numbers). skip (with fused): leave out the second pass (passes = 1) when that Gram, G2,
    has max|G2 - I| <= skip. The second pass would multiply the block by R2^-1 with R2 = chol(G2)
    = I + O(max|G2 - I|), so it could change the block by about that much; at skip = 1e-14 this is
    the size of the rounding error of G2 itself (order u log2 n for n ~ 1e8)."""
    n, p = W.shape
    if G is None:
        G = _gram(W, W)
    G = (G + G.T) / 2
    ev = np.linalg.eigvalsh(G)
    if ev[0] > thr * thr and ev[0] > 1e-10 * ev[-1]:
        B = np.eye(p)
        for it in range(2):
            if it:
                if fused and skip is not None and np.abs(G2 - np.eye(p)).max() <= skip:
                    return W, B, 1
                G = G2 if fused else _gram(W, W); G = (G + G.T) / 2
            R = np.linalg.cholesky(G).T                     # G = R^T R
            Rinv = cp.asarray(np.linalg.inv(R))
            if fused and not it:
                g = _grid('btrans_gram')
                part = cp.empty(g * p * p)
                _bk('btrans_gram')((g,), (256,), (W, Rinv, np.int64(n), np.int32(p), part))
                G2 = cp.asnumpy(part).reshape(g, p, p).sum(axis=0)
            else:
                _bk('btrans')(((n + 255) // 256,), (256,), (W, Rinv, np.int64(n), np.int32(p)))
            B = R @ B
        return W, B, 2
    cols = [cp.ascontiguousarray(W[:, i]) for i in range(p)]
    Qs, B = _qr2(cols, thr)
    return (cp.stack(Qs, axis=1) if Qs else None), B, 0


def band_lanczos_block(matvec, V, nmax=600, check=None, tol=1e-10, every=10, defl=1e-10, fused=True,
                       epilogue=True, cholqr_skip=1e-14):
    """band_lanczos with the block kept as one (dim, p) array: one two-vector matvec per step,
    block products by cuBLAS and fused update kernels. Same recurrence, results and stopping rule.
    fused: the Gram matrices of the updated block come from the update passes themselves.
    With fused epilogues, A = Q^T HQ comes from the product epilogue when the matvec has `gram`;
    cholqr_skip, see _orth_block (None: always two Cholesky QR passes).
    V is consumed: pass it without keeping a reference, or its memory stays allocated."""
    p_in = V.shape[1]
    norm0 = float(np.sqrt(np.max(np.diag(_gram(V, V)))))
    if norm0 == 0:
        return dict(lam=np.zeros(0), q=np.zeros((0, p_in)), steps=0, converged=True, exhausted=True)
    Q, B0, _ = _orth_block(V, defl * norm0)
    del V                                  # Q is V's array (orthonormalised in place) or a new one
    gram = getattr(matvec, 'gram', None) if fused and epilogue else None
    skip = cholqr_skip if fused else None
    passes = []
    A_blocks, B_blocks = [], []
    Q_prev, last, scale = None, None, 1.0
    converged = exhausted = False
    steps = 0
    lam = qk = None

    def lehmann():
        sizes = [a.shape[0] for a in A_blocks]
        off = np.concatenate([[0], np.cumsum(sizes)])
        T = np.zeros((off[-1], off[-1]))
        for j, a in enumerate(A_blocks):
            T[off[j]:off[j + 1], off[j]:off[j + 1]] = a
            if j + 1 < len(A_blocks):
                b = B_blocks[j]
                T[off[j + 1]:off[j + 2], off[j]:off[j + 1]] = b
                T[off[j]:off[j + 1], off[j + 1]:off[j + 2]] = b.T
        if len(T) > 1500:
            ev, U = (cp.asnumpy(x) for x in cp.linalg.eigh(cp.asarray(T)))
        else:
            ev, U = np.linalg.eigh(T)
        return ev, U[:B0.shape[0], :].T @ B0

    for j in range(nmax):
        if gram is not None and Q.shape[1] == 2:
            HQ, A = gram(Q)
        else:
            HQ = matvec(Q)
            if HQ.ndim == 1:
                HQ = HQ[:, None]
            A = _gram(Q, HQ)
        A = (A + A.T) / 2
        G = None
        if fused:
            C = _bupd_gram(HQ, Q, A, Q_prev, B_blocks[-1].T if Q_prev is not None else None, mode=0)
            G = _bupd_gram(HQ, Q, C, mode=1)     # local reorthogonalisation; G = HQ^T HQ after it
        else:
            if Q_prev is not None:
                _bupd(HQ, Q, A, Q_prev, B_blocks[-1].T)
            else:
                _bupd(HQ, Q, A)
            C = _gram(Q, HQ)                     # local reorthogonalisation against the current block
            _bupd(HQ, Q, C)
        A_blocks.append(A); steps = j + 1
        scale = max(scale, np.abs(np.linalg.eigvalsh(A)).max())
        Q_next, Bn, npass = _orth_block(HQ, defl * scale, G=G, fused=fused, skip=skip)
        passes.append(npass)
        del HQ
        exhausted = Q_next is None
        if check is not None and (steps % every == 0 or exhausted or steps == nmax):
            lam, qk = lehmann()
            g = np.array([(qk.T / (z - lam)) @ qk for z in check])
            if last is not None and np.abs(g - last).max() <= tol * np.abs(g).max():
                converged = True
            last = g
        if converged or exhausted:
            break
        B_blocks.append(Bn)
        Q_prev, Q = Q, Q_next
    del Q, Q_prev
    if lam is None or len(lam) != sum(a.shape[0] for a in A_blocks):
        lam, qk = lehmann()
    return dict(lam=lam, q=qk, steps=steps, converged=bool(converged or exhausted), exhausted=exhausted,
                cholqr_second=int(sum(1 for x in passes if x == 2)), cholqr_one=int(sum(1 for x in passes if x == 1)))


def cf_eval(b0sq, a, b, z):
    """<v|(z - H)^-1|v> from Lanczos coefficients."""
    if b0sq == 0:
        return 0j
    g = 0j
    for n in range(len(a) - 1, 0, -1):
        g = b[n - 1] ** 2 / (z - a[n] - g)
    return b0sq / (z - a[0] - g)


def lanczos_ground_fused(mv, dim, tol=1e-12, rtol=1e-10, maxit=1500, seed=7, trial=None):
    """lanczos_ground_lowmem with fused vector passes. mv needs the fast engine's `dot` and `step`.

    Same start vector, recurrence and stopping rule; three vectors in memory in each pass. The
    Lanczos vectors are stored unnormalised: v_k = c_k w_k with c_k = 1/beta_k (c_0 = 1), so no pass
    is spent on scaling. Pass 1, per iteration: one kernel gives y = c_k H w_k and a_k = <c_k w_k|y>;
    one pass gives w_{k+1} = (y - a_k c_k w_k) - beta_k c_{k-1} w_{k-1} (written over w_{k-1}) and
    beta_{k+1} = |w_{k+1}|. Pass 2, per iteration: one kernel forms the same w_{k+1} from H w_k held
    in registers and adds s_{k+1} c_{k+1} w_{k+1} to psi. Both passes use the same expression with
    explicit rounding intrinsics and the same scalar arguments, so pass 2 rebuilds pass 1's vectors
    bit for bit, as the unfused code does. Reductions are in fixed order."""
    def start():
        v = cp.random.RandomState(seed).standard_normal(dim)
        v /= cp.linalg.norm(v)
        return v
    if trial is not None:
        start = trial
    alphas, betas = [], []
    w, wm, y = start(), cp.zeros(dim), cp.empty(dim)
    c, cm = 1.0, 1.0                       # scales of w (current) and wm (previous)
    E_old = None
    for k in range(maxit):
        a = mv.dot(w, c, y); alphas.append(a)
        bprev = betas[-1] if k > 0 else 0.0
        b = math.sqrt(_lupd(y, w, wm, a * c, bprev * cm))     # wm <- w_{k+1}
        if k % 5 == 4 or b < 1e-14:
            ev, evec = np.linalg.eigh(np.diag(alphas) + np.diag(betas, 1) + np.diag(betas, -1))
            resid = abs(b * evec[-1, 0])          # Ritz residual estimate of the lowest pair
            if (E_old is not None and abs(ev[0] - E_old) < tol and resid < rtol) or b < 1e-14:
                break
            E_old = ev[0]
        betas.append(b)
        w, wm = wm, w; cm, c = c, 1.0 / b
    del w, wm, y
    n = len(alphas)
    Tm = np.diag(alphas) + np.diag(betas[:n - 1], 1) + np.diag(betas[:n - 1], -1)
    ev, evec = np.linalg.eigh(Tm); s = evec[:, 0]
    w, wm = start(), cp.zeros(dim)
    psi = s[0] * w
    c, cm = 1.0, 1.0
    for k in range(n - 1):
        bprev = betas[k - 1] if k > 0 else 0.0
        cn = 1.0 / betas[k]
        mv.step(w, wm, psi, c, alphas[k] * c, bprev * cm, s[k + 1] * cn)    # wm <- w_{k+1}; psi += s c w
        w, wm = wm, w; cm, c = c, cn
    del w, wm
    psi /= cp.linalg.norm(psi)
    hpsi = mv(psi)
    cp.ElementwiseKernel('float64 x, float64 e', 'float64 y', 'y -= e*x',
                         'ritz_residual')(psi, ev[0], hpsi)
    r = float(cp.linalg.norm(hpsi))
    return dict(E0=float(ev[0]), E1=second_ritz(alphas, betas[:n - 1], ev), psi=psi,
                iterations=n, residual=r, converged=bool(r < 1e-8))


# Guard of the spin-flip derivation: largest asymmetry of the Hamiltonian under R = exp(i pi S_y),
# and largest |R psi - eps psi|, for which the hole part is derived from the particle part.
SPIN_FLIP_HAM_TOL = 1e-12
SPIN_FLIP_PSI_TOL = 1e-6


class Solver:
    """Exact ground state and Nambu cluster Green function of an impurity in its R0, Sz=0 sector."""

    def __init__(self, imp, engine='sparse', log=print):
        self.imp, self.log, self.engine = imp, log, engine
        self.model = IrrepModel(imp)
        self.basis = Basis(self.model.labels)
        if engine == 'sparse':
            self.factory = self._sparse_factory
        else:
            from .kernels import MatrixFree
            self.mf = MatrixFree(self.model, self.basis)
            self.factory = self.mf.factory
            if engine == 'fast':
                from .fast import FastMatrixFree
                self.fmf = FastMatrixFree(self.mf)
                self.factory = self.fmf.factory
        self.timing = {}

    def _apply(self, psi, src, dst, kind, spin, a):
        if self.engine == 'sparse':
            return cp.asarray(ham.apply_operator(cp.asnumpy(psi), src, dst, kind, spin, a))
        return self.mf.apply(psi, src, dst, kind, spin, a)

    def _sparse_factory(self, sector):
        t = time.perf_counter()
        H = ham.build(self.model, sector)
        mv, Hg = sparse_matvec(H)
        self.timing.setdefault('build', 0.0); self.timing['build'] += time.perf_counter() - t
        return mv

    def _matrix_free(self):
        """The matrix-free kernels (built on demand for the sparse engine, which uses them only for R psi)."""
        if not hasattr(self, 'mf'):
            from .kernels import MatrixFree
            self.mf = MatrixFree(self.model, self.basis)
        return self.mf

    def ground_state(self, S=0, R=0, fused=True, slater_start=False, preconditioned=False):
        """fused: lanczos_ground_fused where the engine provides the fused kernels (fast engine)."""
        t = time.perf_counter()
        sec = Sector(self.basis, S, R)
        mv = self.factory(sec)
        trial = None
        if preconditioned:
            if self.engine != 'fast':
                raise ValueError('the preconditioned ground solver requires the fast engine')
            from .preconditioned import ground
            res = ground(self, sec)
        elif self.engine == 'sparse':
            res = lanczos_ground(mv, sec.dim)
        elif fused and hasattr(mv, 'step'):
            if slater_start:
                from .slater import trial_start
                trial = trial_start(self, sec)
            res = lanczos_ground_fused(mv, sec.dim, trial=trial)
        else:
            res = lanczos_ground_lowmem(mv, sec.dim)
        cp.cuda.Device().synchronize()
        self.timing['ground_state'] = time.perf_counter() - t
        res.setdefault('slater_start_used', trial is not None)
        if trial is not None:
            # The ground residual does not certify excited states from a biased seed.
            res['trial_next_ritz'], res['E1'] = res['E1'], None
        self.gs_sector, self.gs = sec, res
        if not res['converged']:
            raise RuntimeError(f'ground state not converged: residual {res["residual"]:.2e} after {res["iterations"]} iterations')
        self.log(f'sector S={S} R={R} dim {sec.dim}: E0 {res["E0"]:.12f} (next {res["E1"]}), '
                 f'{res["iterations"]} iterations, residual {res["residual"]:.2e}, {self.timing["ground_state"]:.1f} s')
        return res

    def green(self, freqs, nmax=400):
        """Nambu cluster Green function in the site basis, order [i up (i<ns), i down-hole], at z = i*w."""
        t = time.perf_counter()
        ns, E0 = self.imp.ns, self.gs['E0']
        psi = self.gs['psi']
        zs = [1j * w for w in freqs]
        GMO = np.zeros((len(freqs), 4, 2, 2), complex)
        self.cf = {}
        for a in range(4):                     # cluster MO a carries label a
            secp = Sector(self.basis, self.gs_sector.S + 1, self.gs_sector.R ^ a)
            sech = Sector(self.basis, self.gs_sector.S - 1, self.gs_sector.R ^ a)
            g = self.gs_sector
            mvp, mvh = self.factory(secp), self.factory(sech)
            P = lambda v: cf_coefficients(mvp, v, nmax, check=[z + E0 for z in zs])
            Hh = lambda v: cf_coefficients(mvh, v, nmax, check=[-z + E0 for z in zs])
            v0 = self._apply(psi, g, secp, 'c+', 'up', a); v1 = self._apply(psi, g, secp, 'c', 'dn', a)
            cP = [P(v0), P(v1)]; v0 += v1; del v1; cP.append(P(v0)); del v0
            v0 = self._apply(psi, g, sech, 'c', 'up', a); v1 = self._apply(psi, g, sech, 'c+', 'dn', a)
            cH = [Hh(v0), Hh(v1)]; v0 += v1; del v1; cH.append(Hh(v0)); del v0
            self.cf[a] = (cP, cH)
            for k, z in enumerate(zs):
                p = [cf_eval(c['b0sq'], c['a'], c['b'], z + E0) for c in cP]
                h = [-cf_eval(c['b0sq'], c['a'], c['b'], -z + E0) for c in cH]
                g00, g11 = p[0] + h[0], p[1] + h[1]
                g01 = (p[2] - p[0] - p[1]) / 2 + (h[2] - h[0] - h[1]) / 2
                GMO[k, a] = [[g00, g01], [g01, g11]]
        phi = self.model.O[:ns, :4]
        G = np.zeros((len(freqs), 2 * ns, 2 * ns), complex)
        for A in range(2):
            for B in range(2):
                G[:, A * ns:(A + 1) * ns, B * ns:(B + 1) * ns] = np.einsum('ia,ja,ka->kij', phi, phi, GMO[:, :, A, B])
        cp.cuda.Device().synchronize()
        self.timing['green'] = time.perf_counter() - t
        return G

    def spin_flip(self, psi):
        """Guard of the spin-flip derivation. R = exp(i pi S_y): R c_up R^-1 = c_dn,
        R c_dn R^-1 = -c_up; in S = 0 it sends |u, d> to |d, u> with sign +1. H commutes with R when
        h_up = h_dn, Delta = Delta^T (singlet) and W_abcd = W_cdab. Returns (record, psi_s): psi_s =
        (psi + eps R psi) / |psi + eps R psi| if H commutes with R, the sector has S = 0 and
        min over eps of |R psi - eps psi| <= SPIN_FLIP_PSI_TOL; None otherwise. psi_s is exactly
        R-symmetric in floating point (the sum is formed from the same two numbers at i and R(i))."""
        m, g = self.model, self.gs_sector
        Wd = {w[:4]: w[4] for w in m.W}
        rec = dict(h_asym=float(np.abs(m.h_up - m.h_dn).max()), d_asym=float(np.abs(m.D - m.D.T).max()),
                   w_asym=float(max((abs(w - Wd.get((c, d, a, b), 0.0)) for (a, b, c, d), w in Wd.items()), default=0.0)),
                   S=int(g.S), psi_asym=None, parity=None)
        rec['hamiltonian_ok'] = bool(max(rec['h_asym'], rec['d_asym'], rec['w_asym']) <= SPIN_FLIP_HAM_TOL and g.S == 0)
        if not rec['hamiltonian_ok']:
            return rec, None
        mf = self._matrix_free()
        dm, dp = mf.spin_flip_norms(psi, g)              # |R psi - psi|, |R psi + psi|
        eps = 1 if dm <= dp else -1
        rec.update(psi_asym=float(min(dm, dp)), parity=eps)
        if min(dm, dp) > SPIN_FLIP_PSI_TOL:
            return rec, None
        return rec, mf.spin_flip_combine(psi, g, eps, 1.0 / max(dm, dp))   # |psi + eps R psi| = max(dm, dp)

    def lehmann(self, check_freqs=(0.05, 0.2, 1.0, 5.0), real_grid=None, eta=None, tol=1e-10,
                nmax=600, every=10, fused=True, spin_flip='auto', axis_exchange=True, parity_chains=True,
                two_blocks=True, staged_block=False, staged_fraction=None, pinned_host=True, host_limit=None, **band):
        """Lehmann form of the Nambu cluster Green function by band Lanczos, one block of two
        vectors per irrep and per particle/hole part.

        Returns dict(W, Q, info, blocks, spin_flip): G(z)[I, J] = sum_k Q[k, I] Q[k, J] / (z - W[k])
        in the site basis, order [i up (i < ns), i down-hole]; blocks[a] = (poles, q (n, 2)) is the
        same in the irrep-a Nambu pair (c_a,up, c+_a,dn). Convergence is tested at i*w for w in
        check_freqs and, with real_grid (array of w) and eta, at w + i*eta.

        spin_flip='auto': if the guard `spin_flip` accepts, psi is replaced by its symmetric
        part psi_s and each hole part is derived from the particle part instead of computed. With
        Rpsi_s = eps psi_s, the hole block (c_up psi_s, c+_dn psi_s) is eps (-R v1, R v0), where
        (v0, v1) = (c+_up psi_s, c_dn psi_s) is the particle block in sector (+1, r). R is unitary,
        commutes with H and maps (+1, r) onto (-1, r), so band Lanczos on the hole block would build
        the R-image of the particle Krylov space: same Ritz values lam, weights (-q[:, 1], q[:, 0])
        (eps cancels in q q^T), poles E0 - lam. The hole part at its check point -z + E0 is the
        particle part at the mirror point -conj(z) + E0, conjugated, so the particle part is also
        checked there; with Matsubara points and a grid symmetric about 0 these are the same points
        and the stopping rule stops where the hole part's own would. spin_flip=False: both
        parts computed separately in every irrep. axis_exchange reuses the x-odd block for
        the y-odd irrep after exact Hamiltonian symmetry and projected-state checks. staged_block
        uses the host-staged two-column recurrence; staged_fraction caps its device-resident prefix
        and host_limit is in bytes. band: further options of band_lanczos_block."""
        if nmax < 1 or every < 1 or not np.isfinite(tol):
            raise ValueError('expected positive iteration count and interval, and a finite tolerance')
        if spin_flip not in ('auto', False):
            raise ValueError("spin_flip must be 'auto' or False")
        if staged_fraction is not None and not 0.0 <= staged_fraction <= 1.0:
            raise ValueError('staged_fraction must be in [0, 1]')
        if host_limit is not None and host_limit < 0:
            raise ValueError('host_limit must be nonnegative')
        t = time.perf_counter()
        ns, E0, psi, g = self.imp.ns, self.gs['E0'], self.gs['psi'], self.gs_sector
        sf = dict(mode=spin_flip, used=False)
        if spin_flip == 'auto':
            rec, psi_s = self.spin_flip(psi)
            sf.update(rec)
            if psi_s is not None:
                psi, sf['used'] = psi_s, True
            del psi_s
        zs = [1j * w for w in check_freqs]
        if real_grid is not None:
            zs += [w + 1j * eta for w in real_grid]
        phi = self.model.O[:ns, :4]
        Ws, Qs, info, blocks = [], [], [], {}
        exchange = None
        if axis_exchange and spin_flip is not False and self.engine == 'fast':
            from .exchange import exchange_state
            try:
                result = exchange_state(self, psi)
            except cp.cuda.memory.OutOfMemoryError:
                result = None
            if result is not None:
                psi, exchange = result
            del result
            # The projection's full-size scratch can otherwise displace live
            # band vectors from device-local memory on a managed-memory driver.
            if exchange is not None:
                cp.get_default_memory_pool().free_all_blocks()
        for a in range(4):
            if a == 2 and exchange is not None:
                w, q = blocks[1]
                q = q * np.array([1., exchange['gauge']])
                blocks[a] = (w.copy(), q)
                Ws.append(w)
                Qs.append(np.concatenate([np.outer(q[:,0],phi[:,a]), np.outer(q[:,1],phi[:,a])], axis=1))
                info.extend([dict(row, irrep=a, derived=True, exchange_from=1)
                             for row in info if row['irrep'] == 1])
                continue
            rp = None
            for part, S, ops in (('particle', g.S + 1, (('c+', 'up'), ('c', 'dn'))),
                                 ('hole', g.S - 1, (('c', 'up'), ('c+', 'dn')))):
                sec = Sector(self.basis, S, g.R ^ a)
                if part == 'hole' and sf['used']:
                    r = dict(rp, q=np.stack([-rp['q'][:, 1], rp['q'][:, 0]], axis=1))
                else:
                    mv = self.factory(sec)
                    check = [z + E0 for z in zs] if part == 'particle' else [-z + E0 for z in zs]
                    if sf['used']:
                        # the derived hole part is converged where the particle part is checked at the
                        # mirror points -conj(z): add them (the same points again on Matsubara and on a
                        # grid symmetric about 0, so the stopping step is unchanged there)
                        check += [-z.conjugate() + E0 for z in zs]
                    if self.engine == 'fast':
                        def sources():
                            return [self._apply(psi, g, sec, k, s, a) for k, s in ops]
                        fallback = None
                        specialized = fused and not band
                        if (parity_chains and specialized and exchange is not None
                                and exchange['gauge'] == -1 and a in (0, 3)):
                            from .parity import chains, UnbalancedChannels
                            try:
                                r = chains(self, sec, exchange['parity'], mv, sources, check, tol, every, nmax)
                            except UnbalancedChannels:
                                fallback = 'unbalanced parity channels'
                                r = None
                        elif two_blocks and specialized:
                            from .block2 import run, DirectBandRequired
                            try:
                                if staged_block:
                                    from .paged import paged_block
                                    q0, q1 = sources()
                                    r = paged_block(mv, q0, q1, check, tol=tol, every=every, nmax=nmax,
                                                    pinned=pinned_host, fraction=staged_fraction,
                                                    host_limit=host_limit)
                                else:
                                    r = run(mv, cp.stack(sources(), axis=1), check, every, tol, nmax)
                            except (DirectBandRequired, ArithmeticError) as error:
                                fallback = str(error)
                                r = None
                        else:
                            r = None
                        if r is None:
                            r = band_lanczos_block(mv, cp.stack(sources(), axis=1), nmax=nmax,
                                                   check=check, tol=tol, every=every, fused=fused, **band)
                            if fallback:
                                r['direct_fallback'] = fallback
                    else:
                        r = band_lanczos(mv, [self._apply(psi, g, sec, k, s, a) for k, s in ops], nmax=nmax,
                                         check=check, tol=tol, every=every)
                    self.log(f'irrep {a} {part}: {r["steps"]} Lanczos steps, '
                             f'{time.perf_counter()-t:.1f} s since Lehmann start')
                    del mv
                if part == 'particle':
                    rp = r
                Ws.append(r['lam'] - E0 if part == 'particle' else E0 - r['lam'])
                bW, bq = blocks.get(a, (np.zeros(0), np.zeros((0, 2))))
                blocks[a] = (np.concatenate([bW, Ws[-1]]), np.concatenate([bq, r['q']]))
                Qs.append(np.concatenate([np.outer(r['q'][:, 0], phi[:, a]), np.outer(r['q'][:, 1], phi[:, a])], axis=1))
                info.append(dict(irrep=a, part=part, dim=sec.dim, steps=r['steps'], poles=len(r['lam']),
                                 converged=r['converged'], exhausted=r['exhausted'],
                                 derived=bool(part == 'hole' and sf['used'])))
                if not info[-1]['derived']:
                    info[-1].update(direct_fallback=r.get('direct_fallback'), two_blocks=r.get('two_blocks', False),
                                    parity_chains=r.get('parity_chains', False), paged=r.get('paged', False),
                                    staged_bytes=r.get('host_buffer_bytes'), cached_bytes=r.get('cached_bytes'),
                                    cholqr_second=r.get('cholqr_second'), cholqr_one=r.get('cholqr_one'))
        del psi
        cp.cuda.Device().synchronize()
        self.timing['lehmann'] = time.perf_counter() - t
        return dict(W=np.concatenate(Ws), Q=np.concatenate(Qs), info=info, blocks=blocks, spin_flip=sf, axis_exchange=exchange)


def lehmann_green(L, zs):
    """G(z) from a Lehmann form dict(W, Q), one (2ns, 2ns) matrix per z."""
    W, Q = L['W'], L['Q']
    return np.array([(Q.T / (z - W)) @ Q for z in zs])
