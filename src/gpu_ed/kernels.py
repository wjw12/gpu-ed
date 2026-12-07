"""Matrix-free Hamiltonian and fermion operators on the GPU (CUDA C through CuPy RawKernel).

Gather form: H is real symmetric, so y[r] = sum_s <s|H|r> x[s]. Each term of H is applied
to the output state r, and x is read at the image. One CUDA block per up-string row of the
sector, one thread per down string. Nothing is stored but the term lists and rank tables
(2^M entries). The Fock ordering and signs are those of `hamiltonian.py`, which is the
reference this kernel is checked against.
"""
import numpy as np
import cupy as cp

_SRC = r'''
typedef long long ll;
__device__ __forceinline__ int par(ll s) { return __popcll(s) & 1; }
__device__ __forceinline__ ll below(ll s, int a) { return s & ((1LL << a) - 1); }

__device__ __forceinline__ ll idx(ll u, ll d, const ll* soff, const int* cnt, const int* rank,
                                  const int* lof, int S, int R) {
    int n = __popcll(u); int l = lof[u];
    return soff[n * 4 + l] + (ll)rank[u] * cnt[(n - S) * 4 + (l ^ R)] + rank[d];
}

extern "C" __global__ void hmul(
    const double* __restrict__ x, double* __restrict__ y,
    const ll* __restrict__ row_u, const ll* __restrict__ row_start, const int* __restrict__ row_len,
    const int* __restrict__ row_doff, int nrows,
    const int* __restrict__ rank, const int* __restrict__ lof, const int* __restrict__ dmem,
    const ll* __restrict__ soff, const int* __restrict__ cnt, int S, int R,
    int n1u, const int* __restrict__ ua, const int* __restrict__ ub, const double* __restrict__ uh,
    int n1d, const int* __restrict__ da, const int* __restrict__ db, const double* __restrict__ dh,
    int npr, const int* __restrict__ pa, const int* __restrict__ pb, const double* __restrict__ pg,
    int nw, const int* __restrict__ wa, const int* __restrict__ wb, const int* __restrict__ wc,
    const int* __restrict__ wd, const double* __restrict__ wv)
{
    int k = blockIdx.x;
    if (k >= nrows) return;
    const ll u = row_u[k]; const ll start = row_start[k]; const int len = row_len[k]; const int doff = row_doff[k];
    const int nu = __popcll(u);
    for (int j = threadIdx.x; j < len; j += blockDim.x) {
        const ll d = dmem[doff + j];
        double acc = 0.0;
        for (int t = 0; t < n1u; ++t) {                       // c+_a c_b, up
            int a = ua[t], b = ub[t];
            if (a == b) { if ((u >> a) & 1) acc += uh[t] * x[start + j]; continue; }
            if (!((u >> b) & 1) || ((u >> a) & 1)) continue;
            ll u1 = u ^ (1LL << b);
            int sg = par(below(u, b)) ^ par(below(u1, a));
            double v = x[idx(u1 | (1LL << a), d, soff, cnt, rank, lof, S, R)];
            acc += sg ? -uh[t] * v : uh[t] * v;
        }
        for (int t = 0; t < n1d; ++t) {                       // c+_a c_b, down
            int a = da[t], b = db[t];
            if (a == b) { if ((d >> a) & 1) acc += dh[t] * x[start + j]; continue; }
            if (!((d >> b) & 1) || ((d >> a) & 1)) continue;
            ll d1 = d ^ (1LL << b);
            int sg = par(below(d, b)) ^ par(below(d1, a));
            double v = x[idx(u, d1 | (1LL << a), soff, cnt, rank, lof, S, R)];
            acc += sg ? -dh[t] * v : dh[t] * v;
        }
        for (int t = 0; t < npr; ++t) {                       // g (c+_a,up c+_b,dn + c_b,dn c_a,up)
            int a = pa[t], b = pb[t];
            int ua_ = (u >> a) & 1, db_ = (d >> b) & 1;
            if (!ua_ && !db_) {
                int sg = (nu & 1) ^ par(below(u, a)) ^ par(below(d, b));
                double v = x[idx(u | (1LL << a), d | (1LL << b), soff, cnt, rank, lof, S, R)];
                acc += sg ? -pg[t] * v : pg[t] * v;
            } else if (ua_ && db_) {
                int sg = par(below(u, a)) ^ ((nu - 1) & 1) ^ par(below(d, b));
                double v = x[idx(u ^ (1LL << a), d ^ (1LL << b), soff, cnt, rank, lof, S, R)];
                acc += sg ? -pg[t] * v : pg[t] * v;
            }
        }
        for (int t = 0; t < nw; ++t) {                        // w c+_a c_b (up) c+_c c_d (down)
            int a = wa[t], b = wb[t], c = wc[t], e = wd[t];
            ll u2 = u, d2 = d; int sg = 0;
            if (a == b) { if (!((u >> a) & 1)) continue; }
            else {
                if (!((u >> b) & 1) || ((u >> a) & 1)) continue;
                ll u1 = u ^ (1LL << b); sg ^= par(below(u, b)) ^ par(below(u1, a)); u2 = u1 | (1LL << a);
            }
            if (c == e) { if (!((d >> c) & 1)) continue; }
            else {
                if (!((d >> e) & 1) || ((d >> c) & 1)) continue;
                ll d1 = d ^ (1LL << e); sg ^= par(below(d, e)) ^ par(below(d1, c)); d2 = d1 | (1LL << c);
            }
            double v = (u2 == u && d2 == d) ? x[start + j] : x[idx(u2, d2, soff, cnt, rank, lof, S, R)];
            acc += sg ? -wv[t] * v : wv[t] * v;
        }
        y[start + j] = acc;
    }
}

// y = O x for one fermion operator O, gather form over the destination sector.
// kind: 0 c+_a,up  1 c_a,up  2 c+_a,dn  3 c_a,dn
extern "C" __global__ void fop(
    const double* __restrict__ x, double* __restrict__ y,
    const ll* __restrict__ row_u, const ll* __restrict__ row_start, const int* __restrict__ row_len,
    const int* __restrict__ row_doff, int nrows,
    const int* __restrict__ rank, const int* __restrict__ lof, const int* __restrict__ dmem,
    const ll* __restrict__ soff_src, const int* __restrict__ cnt, int Ssrc, int Rsrc, int kind, int a)
{
    int k = blockIdx.x;
    if (k >= nrows) return;
    const ll u = row_u[k]; const ll start = row_start[k]; const int len = row_len[k]; const int doff = row_doff[k];
    const int nu = __popcll(u);
    for (int j = threadIdx.x; j < len; j += blockDim.x) {
        const ll d = dmem[doff + j];
        double v = 0.0;
        if (kind == 0 && ((u >> a) & 1)) {
            int sg = par(below(u, a));
            v = x[idx(u ^ (1LL << a), d, soff_src, cnt, rank, lof, Ssrc, Rsrc)]; if (sg) v = -v;
        } else if (kind == 1 && !((u >> a) & 1)) {
            int sg = par(below(u, a));
            v = x[idx(u | (1LL << a), d, soff_src, cnt, rank, lof, Ssrc, Rsrc)]; if (sg) v = -v;
        } else if (kind == 2 && ((d >> a) & 1)) {
            int sg = (nu & 1) ^ par(below(d, a));
            v = x[idx(u, d ^ (1LL << a), soff_src, cnt, rank, lof, Ssrc, Rsrc)]; if (sg) v = -v;
        } else if (kind == 3 && !((d >> a) & 1)) {
            int sg = (nu & 1) ^ par(below(d, a));
            v = x[idx(u, d | (1LL << a), soff_src, cnt, rank, lof, Ssrc, Rsrc)]; if (sg) v = -v;
        }
        y[start + j] = v;
    }
}

// Spin flip R = exp(i pi S_y) on an S = 0 sector: (R x)(u, d) = x(d, u), sign +1 when n_up = n_dn.
// mode 0: part[row] = (sum (Rx - x)^2, sum (Rx + x)^2) over the row (bgram-style tree, fixed order);
// mode 1: y = (x + eps R x) * scale, with eps = +-1. The sum is formed from the same two numbers at
// (u, d) and (d, u), so y is exactly R-symmetric (eps = 1) or antisymmetric (eps = -1).
extern "C" __global__ void sflip(
    const double* __restrict__ x, double* __restrict__ y,
    const ll* __restrict__ row_u, const ll* __restrict__ row_start, const int* __restrict__ row_len,
    const int* __restrict__ row_doff, int nrows,
    const int* __restrict__ rank, const int* __restrict__ lof, const int* __restrict__ dmem,
    const ll* __restrict__ soff, const int* __restrict__ cnt, int R, int mode, double eps, double scale,
    double* __restrict__ part)
{
    __shared__ double red[2][256];
    int k = blockIdx.x;
    if (k >= nrows) return;
    const ll u = row_u[k]; const ll start = row_start[k]; const int len = row_len[k]; const int doff = row_doff[k];
    double s0 = 0.0, s1 = 0.0;
    for (int j = threadIdx.x; j < len; j += blockDim.x) {
        const ll d = dmem[doff + j];
        const double p = x[start + j];
        const double r = x[idx(d, u, soff, cnt, rank, lof, 0, R)];
        if (mode == 0) {
            const double m = __dsub_rn(r, p), q = __dadd_rn(r, p);
            s0 += m * m; s1 += q * q;
        } else {
            y[start + j] = __dmul_rn(__dadd_rn(p, __dmul_rn(eps, r)), scale);
        }
    }
    if (mode != 0) return;
    red[0][threadIdx.x] = s0; red[1][threadIdx.x] = s1;
    __syncthreads();
    for (int h = blockDim.x / 2; h > 0; h >>= 1) {
        if (threadIdx.x < h) { red[0][threadIdx.x] += red[0][threadIdx.x + h]; red[1][threadIdx.x] += red[1][threadIdx.x + h]; }
        __syncthreads();
    }
    if (threadIdx.x == 0) { part[2 * k] = red[0][0]; part[2 * k + 1] = red[1][0]; }
}
'''

_mod = None


def _kernels():
    global _mod
    if _mod is None:
        _mod = cp.RawModule(code=_SRC, options=('-std=c++14',))
    return _mod.get_function('hmul'), _mod.get_function('fop')


def _sflip():
    _kernels()
    return _mod.get_function('sflip')


class MatrixFree:
    """Matvec factory and fermion operators for an IrrepModel over a Basis."""

    THREADS = 256

    def __init__(self, model, basis, tol=1e-15):
        self.model, self.basis = model, basis
        M = basis.M
        if M > 30:
            raise ValueError('strings above 30 modes not supported')
        self.rank = cp.asarray(basis.rank.astype(np.int32))
        self.lof = cp.asarray(basis.L_of.astype(np.int32))
        self.cnt = cp.asarray(basis.count.astype(np.int32).ravel())
        classes = [(n, l) for n in range(M + 1) for l in range(4)]
        mem = [basis.members[c] for c in classes]
        self.class_off = {c: o for c, o in zip(classes, np.cumsum([0] + [len(m) for m in mem])[:-1])}
        self.dmem = cp.asarray(np.concatenate(mem).astype(np.int32))

        def lists(A):
            a, b = np.nonzero(np.abs(A) > tol)
            return len(a), cp.asarray(a.astype(np.int32)), cp.asarray(b.astype(np.int32)), cp.asarray(A[a, b])
        self.up1, self.dn1, self.pr = lists(model.h_up), lists(model.h_dn), lists(model.D)
        W = np.array([w[:4] for w in model.W], dtype=np.int32).reshape(-1, 4)
        self.w = (len(model.W),) + tuple(cp.asarray(W[:, i].copy()) for i in range(4)) + \
                 (cp.asarray(np.array([w[4] for w in model.W], float)),)
        self._rows = {}

    def rows(self, sector):
        key = (sector.S, sector.R)
        if key not in self._rows:
            ru, rs, rl, rd = [], [], [], []
            for nu, lu, nd, ld, off, su, sd in sector.blocks:
                u = self.basis.members[(nu, lu)]
                ru.append(u); rs.append(off + np.arange(su, dtype=np.int64) * sd)
                rl.append(np.full(su, sd, np.int32)); rd.append(np.full(su, self.class_off[(nd, ld)], np.int32))
            soff = sector.off.ravel().astype(np.int64)
            self._rows[key] = (cp.asarray(np.concatenate(ru).astype(np.int64)), cp.asarray(np.concatenate(rs)),
                               cp.asarray(np.concatenate(rl)), cp.asarray(np.concatenate(rd)),
                               int(sum(b[5] for b in sector.blocks)), cp.asarray(soff))
        return self._rows[key]

    def factory(self, sector):
        hmul, _ = _kernels()
        ru, rs, rl, rd, nrows, soff = self.rows(sector)
        S, R = np.int32(sector.S), np.int32(sector.R)
        args_tail = (self.rank, self.lof, self.dmem, soff, self.cnt, S, R,
                     np.int32(self.up1[0]), *self.up1[1:], np.int32(self.dn1[0]), *self.dn1[1:],
                     np.int32(self.pr[0]), *self.pr[1:], np.int32(self.w[0]), *self.w[1:])

        def mv(x):
            y = cp.empty_like(x)
            hmul((nrows,), (self.THREADS,), (x, y, ru, rs, rl, rd, np.int32(nrows)) + args_tail)
            return y
        return mv

    def _sflip_args(self, x, sector):
        if sector.S != 0:
            raise ValueError('spin flip maps a sector onto itself only at S = 0')
        ru, rs, rl, rd, nrows, soff = self.rows(sector)
        return nrows, (cp.asarray(x),), (ru, rs, rl, rd, np.int32(nrows), self.rank, self.lof, self.dmem, soff, self.cnt,
                                         np.int32(sector.R))

    def spin_flip_norms(self, x, sector):
        """(|R x - x|, |R x + x|) on an S = 0 sector, R = exp(i pi S_y) (fixed-order sums)."""
        nrows, (x,), head = self._sflip_args(x, sector)
        part = cp.empty(2 * nrows)
        _sflip()((nrows,), (self.THREADS,), (x, x) + head + (np.int32(0), np.float64(0), np.float64(0), part))
        s = np.ascontiguousarray(cp.asnumpy(part).reshape(-1, 2).T).sum(axis=1)
        return float(np.sqrt(s[0])), float(np.sqrt(s[1]))

    def spin_flip_combine(self, x, sector, eps, scale):
        """(x + eps R x) * scale on an S = 0 sector, a new vector."""
        nrows, (x,), head = self._sflip_args(x, sector)
        y = cp.empty(sector.dim)
        _sflip()((nrows,), (self.THREADS,), (x, y) + head + (np.int32(1), np.float64(eps), np.float64(scale), y))
        return y

    def apply(self, x, src, dst, kind, spin, a):
        _, fop = _kernels()
        code = {('c+', 'up'): 0, ('c', 'up'): 1, ('c+', 'dn'): 2, ('c', 'dn'): 3}[(kind, spin)]
        ru, rs, rl, rd, nrows, _ = self.rows(dst)
        soff_src = self.rows(src)[5]
        y = cp.empty(dst.dim)
        fop((nrows,), (self.THREADS,), (cp.asarray(x), y, ru, rs, rl, rd, np.int32(nrows), self.rank, self.lof,
                                        self.dmem, soff_src, self.cnt, np.int32(src.S), np.int32(src.R),
                                        np.int32(code), np.int32(a)))
        return y
