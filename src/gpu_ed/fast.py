"""Table-driven matrix-free Hamiltonian on the GPU, for one vector or a block of two.

Same operator and Fock ordering as the independent reference implementation in `kernels.py`.
What changes is only how each term is found:
- one-spin hops c+_a c_b conserve (n, label) of their string, and their sign depends on that
  string only. They are tabulated once over all 2^M strings as CSR lists of (rank of the image,
  signed coefficient). An up hop then reads x at row_start + (rank' - rank_u) * len + j, a down
  hop at row_start + rank'.
- the two-body term acts on the four cluster orbitals (bits 0..3) of both strings only. It is
  tabulated over the 256 states of those bits: a diagonal value and a CSR list of
  (image bits up, image bits down, signed coefficient).
- the diagonal is du[u] + dd[d] + wdiag[low bits of u and d].
- pairing keeps the reference loop.
A block of NV = 2 vectors is stored interleaved, x[(index) * 2 + v], so one index computation
serves both vectors (band Lanczos of the Nambu pair).

Fused epilogues. The same body, with the product in registers, can also: give the per-row parts of
X^T H X for a block of two (band Lanczos A = Q^T HQ without a separate pass); give y = c H w and
the per-row parts of <c w|y> (ground state, pass 1); or form the next Lanczos vector of pass 2 and
add it to the Ritz vector. The product itself is computed by unchanged code in every mode.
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

// Both Nambu columns at a target index occupy one naturally aligned record.
template<int NV>
__device__ __forceinline__ void add_hop(double (&acc)[NV], const double* x, ll t, double h) {
    if (NV == 2 && (reinterpret_cast<unsigned long long>(x) & 15ULL) == 0) {
        const double2 v = reinterpret_cast<const double2*>(x)[t];
        acc[0] += h*v.x; acc[1] += h*v.y;
    } else for (int v=0; v<NV; ++v) acc[v] += h*x[t*NV+v];
}

// Arguments of the fused epilogues. part: per-row sums; wm: previous Lanczos vector, overwritten by the
// next; psi: Ritz vector being accumulated.
struct Ext { double c, ac, bc, sc; double* part; double* wm; double* psi; const double* block; const int* image; const int* signs; int phase; };

// Sum over the block of P values per thread, in a fixed order: shuffles within each warp, then the
// warps in order. out[m] gets the sum of s[m].
template <int P>
__device__ __forceinline__ void block_sum(double* s, double* out) {
    __shared__ double sh[32][P];
    const int lane = threadIdx.x & 31, warp = threadIdx.x >> 5;
    for (int m = 0; m < P; ++m)
        for (int o = 16; o > 0; o >>= 1) s[m] += __shfl_down_sync(0xffffffffu, s[m], o);
    if (lane == 0) for (int m = 0; m < P; ++m) sh[warp][m] = s[m];
    __syncthreads();
    if (threadIdx.x == 0)
        for (int m = 0; m < P; ++m) {
            double t = 0.0;
            for (int w = 0; w < (int)(blockDim.x >> 5); ++w) t += sh[w][m];
            out[m] = t;
        }
}

// MODE 0: y = H x.  MODE 1 (NV = 2): y = H x and part[row, l * 2 + k] = sum over the row of x_l (H x)_k.
// MODE 2 (NV = 1): y = c H x and part[row] = sum over the row of (c x) y.
// MODE 3 (NV = 1): w = (c H x - ac x) - bc wm, stored in wm, and psi += sc w; y is not used. The
// expression and its rounding intrinsics are those of `lupd` in solver.py, so pass 2 of the ground
// state rebuilds pass 1's vectors bit for bit (MODE 2 stores the same c H x that MODE 3 keeps in a register).
template <int NV, int MODE>
__device__ __forceinline__ void hmul_body(
    const double* __restrict__ x, double* __restrict__ y,
    const ll* __restrict__ row_u, const ll* __restrict__ row_start, const int* __restrict__ row_len,
    const int* __restrict__ row_doff, int nrows,
    const int* __restrict__ rank, const int* __restrict__ lof, const int* __restrict__ dmem,
    const ll* __restrict__ soff, const int* __restrict__ cnt, int S, int R,
    const double* __restrict__ du, const double* __restrict__ dd, const double* __restrict__ wdiag,
    const int* __restrict__ up_ptr, const int* __restrict__ up_tgt, const double* __restrict__ up_val,
    const int* __restrict__ dn_ptr, const int* __restrict__ dn_tgt, const double* __restrict__ dn_val,
    const int* __restrict__ w_ptr, const int* __restrict__ w_tu, const int* __restrict__ w_td,
    const double* __restrict__ w_val, int wbits, int maxn,
    int npr, const int* __restrict__ pa, const int* __restrict__ pb, const double* __restrict__ pg, const Ext ex)
{
    __shared__ ll wbase[64];      // row offset of (u with low bits t) in its down class
    __shared__ ll pbase[64];      // pairing term q: row offset of the up image
    __shared__ int pflag[64];     // bits 0-1: 0 none, 1 create, 2 annihilate; bit 2: up-side sign
    const int k = blockIdx.x;
    if (k >= nrows) return;
    const ll u = row_u[k]; const ll start = row_start[k]; const int len = row_len[k];
    const int doff = row_doff[k];
    const int nu = __popcll(u); const int ru = rank[u];
    const ll wmask = (1LL << wbits) - 1;
    ll mirror_base=0;
    int up_sign=0;
    if (MODE == 7 || MODE == 9) {
        int ui=ex.image[u], li=lof[ui];
        mirror_base=soff[4*nu+li]+(ll)rank[ui]*cnt[4*(nu-S)+(li^R)];
        up_sign=ex.signs[u]^((nu-S)&1);
    }
    const int ulow = (int)(u & wmask);
    const int e0 = up_ptr[u], e1 = up_ptr[u + 1];
    const double du_u = du[u];
    for (int t = threadIdx.x; t < (1 << wbits); t += blockDim.x) {
        const ll u2 = (u & ~wmask) | t;
        if (__popcll(u2) != nu) { wbase[t] = -1; continue; }
        const int l2 = lof[u2];
        wbase[t] = soff[nu * 4 + l2] + (ll)rank[u2] * cnt[(nu - S) * 4 + (l2 ^ R)];
    }
    for (int q = threadIdx.x; q < npr; q += blockDim.x) {
        const int a = pa[q]; int f, sg, n2; ll u2;
        if (!((u >> a) & 1)) { u2 = u | (1LL << a); n2 = nu + 1; f = 1; sg = (nu & 1) ^ par(below(u, a)); }
        else { u2 = u ^ (1LL << a); n2 = nu - 1; f = 2; sg = par(below(u, a)) ^ ((nu - 1) & 1); }
        if (n2 - S < 0 || n2 - S > maxn) f = 0;
        if (f) {
            const int l2 = lof[u2];
            const ll so = soff[n2 * 4 + l2];
            if (so < 0) f = 0;
            else pbase[q] = so + (ll)rank[u2] * cnt[(n2 - S) * 4 + (l2 ^ R)];
        }
        pflag[q] = f | (sg << 2);
    }
    __syncthreads();
    double red[MODE == 5 ? 8 : ((MODE == 7 || MODE == 9) ? 2 : NV * NV)];
    for (int m = 0; m < (MODE == 5 ? 8 : ((MODE == 7 || MODE == 9) ? 2 : NV * NV)); ++m) red[m] = 0.0;
    for (int j = threadIdx.x; j < len; j += blockDim.x) {
        const ll d = dmem[doff + j];
        const ll me = start + j;
        const int ws = (ulow << wbits) | (int)(d & wmask);
        double acc[NV], xm[NV];
        const double dg = du_u + dd[d] + wdiag[ws];
        for (int v = 0; v < NV; ++v) { xm[v] = x[me * NV + v]; acc[v] = dg * xm[v]; }
        for (int e = e0; e < e1; ++e) {                                   // up hops
            const ll t = me + (ll)(up_tgt[e] - ru) * len; const double h = up_val[e];
            add_hop<NV>(acc, x, t, h);
        }
        const int flat = doff + j;
        const int neighbors = dn_ptr[flat];
        const int first = dn_ptr[(1LL << maxn) + (flat >> 5)] + (flat & 31);
        for (int hslot = 0; hslot < neighbors; ++hslot) {
            const int e = first + hslot * 32;
            const ll t = start + dn_tgt[e]; const double h = dn_val[e];
            add_hop<NV>(acc, x, t, h);
        }
        for (int e = w_ptr[ws], f = w_ptr[ws + 1]; e < f; ++e) {          // two-body, off-diagonal
            const ll d2 = (d & ~wmask) | w_td[e];
            const ll t = wbase[w_tu[e]] + rank[d2]; const double h = w_val[e];
            add_hop<NV>(acc, x, t, h);
        }
        for (int q = 0; q < npr; ++q) {                                   // pairing
            const int f = pflag[q] & 3; const int b = pb[q];
            const int db_ = (d >> b) & 1;
            ll d2;
            if (f == 1 && !db_) d2 = d | (1LL << b);
            else if (f == 2 && db_) d2 = d ^ (1LL << b);
            else continue;
            const ll t = pbase[q] + rank[d2];
            const double h = ((pflag[q] >> 2) ^ par(below(d, b))) ? -pg[q] : pg[q];
            add_hop<NV>(acc, x, t, h);
        }
        if (MODE == 7 || MODE == 9) {
            double mate=x[mirror_base+rank[ex.image[d]]];
            double reflected=(up_sign^ex.signs[d]) ? -ex.phase*mate : ex.phase*mate;
            red[0]+=0.5*(xm[0]+reflected)*acc[0];
            red[1]+=0.5*(xm[0]-reflected)*acc[0];
            if (MODE == 7) y[me]=acc[0];
            if (MODE == 9) ex.wm[me]=acc[0]-ex.wm[me];
        }
        if (MODE == 5) {
            const double* c=ex.block;
            double q0=xm[0]*c[0]+xm[1]*c[2], q1=xm[0]*c[1]+xm[1]*c[3];
            double h0=acc[0]*c[0]+acc[1]*c[2], h1=acc[0]*c[1]+acc[1]*c[3];
            double o0=ex.wm[2*me], o1=ex.wm[2*me+1];
            ex.wm[2*me]=h0-(o0*c[4]+o1*c[6]);
            ex.wm[2*me+1]=h1-(o0*c[5]+o1*c[7]);
            red[0]+=q0*h0; red[1]+=q0*h1; red[2]+=q1*h0; red[3]+=q1*h1;
            red[4]+=q0*q0; red[5]+=q0*q1; red[6]+=q1*q0; red[7]+=q1*q1;
        }
        if (MODE == 0 || MODE == 1)
            for (int v = 0; v < NV; ++v) y[me * NV + v] = acc[v];
        if (MODE == 1)
            for (int l = 0; l < NV; ++l) for (int k2 = 0; k2 < NV; ++k2) red[l * NV + k2] += xm[l] * acc[k2];
        if (MODE == 2 || MODE == 4) {
            const double yv = __dmul_rn(ex.c, acc[0]);
            if (MODE == 2) y[me] = yv;
            if (MODE == 4) ex.wm[me] = yv - ex.bc*ex.wm[me];
            red[0] += __dmul_rn(ex.c, xm[0]) * yv;
        }
        if (MODE == 6) {
            double r=acc[0]-ex.ac*xm[0];
            red[0]+=r*r;
        }
        if (MODE == 3) {
            double t = __dsub_rn(__dmul_rn(ex.c, acc[0]), __dmul_rn(ex.ac, xm[0]));
            t = __dsub_rn(t, __dmul_rn(ex.bc, ex.wm[me]));
            ex.wm[me] = t;
            ex.psi[me] = fma(ex.sc, t, ex.psi[me]);
        }
    }
    if (MODE == 7 || MODE == 9) block_sum<2>(red,ex.part+(ll)k*2);
    if (MODE == 5) block_sum<8>(red,ex.part+(ll)k*8);
    if (MODE == 1 || MODE == 2 || MODE == 4 || MODE == 6) block_sum<NV * NV>(red, ex.part + (ll)k * (NV * NV));
}
#define HM_ARGS \
    const ll* __restrict__ row_u, const ll* __restrict__ row_start, const int* __restrict__ row_len, \
    const int* __restrict__ row_doff, int nrows, \
    const int* __restrict__ rank, const int* __restrict__ lof, const int* __restrict__ dmem, \
    const ll* __restrict__ soff, const int* __restrict__ cnt, int S, int R, \
    const double* __restrict__ du, const double* __restrict__ dd, const double* __restrict__ wdiag, \
    const int* __restrict__ up_ptr, const int* __restrict__ up_tgt, const double* __restrict__ up_val, \
    const int* __restrict__ dn_ptr, const int* __restrict__ dn_tgt, const double* __restrict__ dn_val, \
    const int* __restrict__ w_ptr, const int* __restrict__ w_tu, const int* __restrict__ w_td, \
    const double* __restrict__ w_val, int wbits, int maxn, \
    int npr, const int* __restrict__ pa, const int* __restrict__ pb, const double* __restrict__ pg
#define HM_PASS row_u, row_start, row_len, row_doff, nrows, rank, lof, dmem, soff, cnt, S, R, du, dd, wdiag, \
    up_ptr, up_tgt, up_val, dn_ptr, dn_tgt, dn_val, w_ptr, w_tu, w_td, w_val, wbits, maxn, npr, pa, pb, pg
extern "C" __global__ void hmul_fast1(const double* __restrict__ x, double* __restrict__ y, HM_ARGS) {
    const Ext e = {0.0, 0.0, 0.0, 0.0, nullptr, nullptr, nullptr};
    hmul_body<1, 0>(x, y, HM_PASS, e);
}
extern "C" __global__ void hmul_fast2(const double* __restrict__ x, double* __restrict__ y, HM_ARGS) {
    const Ext e = {0.0, 0.0, 0.0, 0.0, nullptr, nullptr, nullptr};
    hmul_body<2, 0>(x, y, HM_PASS, e);
}
extern "C" __global__ void hmul_gram2(const double* __restrict__ x, double* __restrict__ y, HM_ARGS, double* part) {
    const Ext e = {0.0, 0.0, 0.0, 0.0, part, nullptr, nullptr};
    hmul_body<2, 1>(x, y, HM_PASS, e);
}
extern "C" __global__ void hmul_dot1(const double* __restrict__ x, double* __restrict__ y, HM_ARGS, double c, double* part) {
    const Ext e = {c, 0.0, 0.0, 0.0, part, nullptr, nullptr};
    hmul_body<1, 2>(x, y, HM_PASS, e);
}
extern "C" __global__ void hmul_parity(const double* x, double* y, HM_ARGS,
 const int* image,const int* signs,int phase,double* part) {
    const Ext e={0.,0.,0.,0.,part,nullptr,nullptr,nullptr,image,signs,phase};
    hmul_body<1,7>(x,y,HM_PASS,e);
}
extern "C" __global__ void hmul_parity_residual(const double* x, HM_ARGS, double* prev,
 const int* image,const int* signs,int phase,double* part) {
    const Ext e={0.,0.,0.,0.,part,prev,nullptr,nullptr,image,signs,phase};
    hmul_body<1,9>(x,nullptr,HM_PASS,e);
}
extern "C" __global__ void hmul_error(const double* x, HM_ARGS, double energy, double* part) {
    const Ext e={0.,energy,0.,0.,part,nullptr,nullptr,nullptr};
    hmul_body<1,6>(x,nullptr,HM_PASS,e);
}
extern "C" __global__ void hmul_advance(const double* x, HM_ARGS, double* prev, const double* coef, double* part) {
    const Ext e={0.,0.,0.,0.,part,prev,nullptr,coef};
    hmul_body<2,5>(x,nullptr,HM_PASS,e);
}
extern "C" __global__ void hmul_residual1(const double* x, HM_ARGS, double c, double bc, double* wm, double* part) {
    const Ext e={c,0.,bc,0.,part,wm,nullptr};
    hmul_body<1,4>(x,nullptr,HM_PASS,e);
}
extern "C" __global__ void hmul_step1(const double* __restrict__ x, HM_ARGS, double c, double ac, double bc, double sc,
                                      double* wm, double* psi) {
    const Ext e = {c, ac, bc, sc, nullptr, wm, psi};
    hmul_body<1, 3>(x, nullptr, HM_PASS, e);
}
'''

_mod = None


def _kernel(name):
    global _mod
    if _mod is None:
        _mod = cp.RawModule(code=_SRC, options=('-std=c++14',))
    return _mod.get_function(name if isinstance(name, str) else f'hmul_fast{name}')


def _rowsum(part, p):
    """Reduce the row partials on device and transfer only the p FP64 results."""
    return cp.asnumpy(part.reshape(-1, p).sum(axis=0))


def _parity_below(s, a):
    return (np.bitwise_count(s & ((1 << a) - 1)) & 1).astype(np.int64)


def hop_tables(h, rank, M, tol):
    """Diagonal sums and CSR lists of the off-diagonal one-spin hops sum_ab h[a,b] c+_a c_b."""
    s = np.arange(1 << M, dtype=np.int64)
    diag = np.zeros(1 << M)
    src, tgt, val = [], [], []
    for a in range(M):
        for b in range(M):
            if abs(h[a, b]) <= tol:
                continue
            if a == b:
                diag += h[a, a] * ((s >> a) & 1)
                continue
            m = (((s >> b) & 1) == 1) & (((s >> a) & 1) == 0)
            s0 = s[m]; s1 = s0 ^ (1 << b)
            sg = _parity_below(s0, b) ^ _parity_below(s1, a)
            src.append(s0); tgt.append(rank[s1 | (1 << a)]); val.append(np.where(sg, -h[a, b], h[a, b]))
    src = np.concatenate(src) if src else np.zeros(0, np.int64)
    tgt = np.concatenate(tgt) if tgt else np.zeros(0, np.int64)
    val = np.concatenate(val) if val else np.zeros(0)
    order = np.argsort(src, kind='stable')
    ptr = np.zeros((1 << M) + 1, np.int64); np.add.at(ptr, src + 1, 1); ptr = np.cumsum(ptr)
    if ptr[-1] > np.iinfo(np.int32).max:
        raise OverflowError("single-spin neighbor table exceeds 32-bit indexing")
    return diag, ptr.astype(np.int32), tgt[order].astype(np.int32), val[order]


def warp_sliced_hops(csr, members):
    """SELL-32 in down-class traversal order; preserve each state's CSR term order."""
    ptr, target, coeff = csr
    warp = 32
    lengths = np.diff(ptr)[members]
    padded = np.pad(lengths, (0, -len(lengths) % warp))
    widths = padded.reshape(-1, warp).max(axis=1)
    offsets = np.r_[0, np.cumsum(widths, dtype=np.int64) * warp]
    if offsets[-1] > np.iinfo(np.int32).max:
        raise OverflowError("down-spin neighbor table exceeds 32-bit indexing")
    tgt = np.zeros(offsets[-1], dtype=target.dtype)
    val = np.zeros(offsets[-1], dtype=coeff.dtype)
    order = np.arange(len(members))
    first = offsets[order // warp] + order % warp
    for slot in range(lengths.max(initial=0)):
        mask = lengths > slot
        src = ptr[members[mask]] + slot
        dst = first[mask] + slot * warp
        tgt[dst] = target[src]
        val[dst] = coeff[src]
    return np.concatenate([lengths, offsets[:-1]]).astype(np.int32), tgt, val


def two_body_tables(W, wbits):
    """Two-body term on the low `wbits` bits of both strings: diagonal value and CSR list per
    state s = (ulow << wbits) | dlow of (image ulow, image dlow, signed coefficient)."""
    n = 1 << wbits
    diag = np.zeros(n * n)
    rows = [dict() for _ in range(n * n)]
    for ul in range(n):
        for dl in range(n):
            st = (ul << wbits) | dl
            for a, b, c, e, w in W:
                u, d, sg = ul, dl, 0
                if a == b:
                    if not (u >> a) & 1: continue
                else:
                    if not (u >> b) & 1 or (u >> a) & 1: continue
                    u1 = u ^ (1 << b); sg ^= _parity_below(np.int64(u), b) ^ _parity_below(np.int64(u1), a); u = u1 | (1 << a)
                if c == e:
                    if not (d >> c) & 1: continue
                else:
                    if not (d >> e) & 1 or (d >> c) & 1: continue
                    d1 = d ^ (1 << e); sg ^= _parity_below(np.int64(d), e) ^ _parity_below(np.int64(d1), c); d = d1 | (1 << c)
                v = -w if sg else w
                if u == ul and d == dl:
                    diag[st] += v
                else:
                    rows[st][(u, d)] = rows[st].get((u, d), 0.0) + v
    ptr, tu, td, val = [0], [], [], []
    for r in rows:
        for (u, d), v in r.items():
            if v != 0.0:
                tu.append(u); td.append(d); val.append(v)
        ptr.append(len(val))
    return diag, np.array(ptr, np.int32), np.array(tu, np.int32), np.array(td, np.int32), np.array(val, float)


class FastMatrixFree:
    """Factory of y = H x for one vector (shape (dim,)) or a block of two (shape (dim, 2))."""

    THREADS = 256

    def __init__(self, ref, tol=1e-15):
        """ref: a kernels.MatrixFree for the same model and basis (its rank tables and rows are reused)."""
        self.ref = ref
        model, basis = ref.model, ref.basis
        M = basis.M
        rank = basis.rank
        du, *up = hop_tables(model.h_up, rank, M, tol)
        dd, *dn = hop_tables(model.h_dn, rank, M, tol)
        members = np.concatenate([basis.members[n, l] for n in range(M + 1) for l in range(4)])
        dn_entries = len(dn[1])
        dn = warp_sliced_hops(dn, members)
        wbits = 1 + max(max(t[:4]) for t in model.W) if model.W else 1
        if wbits > 6:
            raise ValueError('two-body term must act on the lowest six orbitals')
        wdiag, *wt = two_body_tables(model.W, wbits)
        g = cp.asarray
        self.tables = (g(du), g(dd), g(wdiag), *(g(x) for x in up), *(g(x) for x in dn), *(g(x) for x in wt),
                       np.int32(wbits), np.int32(M), np.int32(ref.pr[0]), *ref.pr[1:])
        if ref.pr[0] > 64:
            raise ValueError('more than 64 pairing terms')
        self.stats = dict(up_entries=len(up[1]), dn_entries=dn_entries, dn_padded_entries=len(dn[1]), w_entries=len(wt[3]), wbits=wbits)

    def factory(self, sector):
        """mv(x) = H x, with fused epilogues as attributes:
        mv.gram(X) -> (H X, X^T H X) for a (dim, 2) block;
        mv.dot(w, c, y) -> y = c H w (written into y) and <c w|y>;
        mv.step(w, wm, psi, c, ac, bc, sc): wm <- (c H w - ac w) - bc wm, psi += sc wm (see lanczos_ground_fused)."""
        ru, rs, rl, rd, nrows, soff = self.ref.rows(sector)
        head = (ru, rs, rl, rd, np.int32(nrows), self.ref.rank, self.ref.lof, self.ref.dmem, soff, self.ref.cnt,
                np.int32(sector.S), np.int32(sector.R))
        k1, k2 = _kernel(1), _kernel(2)
        grid, blk = (nrows,), (self.THREADS,)

        def mv(x):
            if x.ndim == 1 or x.shape[1] == 1:
                y = cp.empty_like(x)
                k1(grid, blk, (cp.ascontiguousarray(x), y) + head + self.tables)
                return y
            assert x.shape[1] == 2
            x = cp.ascontiguousarray(x); y = cp.empty_like(x)
            k2(grid, blk, (x, y) + head + self.tables)
            return y

        def gram(x):
            assert x.ndim == 2 and x.shape[1] == 2
            x = cp.ascontiguousarray(x); y = cp.empty_like(x); part = cp.empty(nrows * 4)
            _kernel('hmul_gram2')(grid, blk, (x, y) + head + self.tables + (part,))
            return y, _rowsum(part, 4).reshape(2, 2)

        def dot(w, c, y):
            part = cp.empty(nrows)
            _kernel('hmul_dot1')(grid, blk, (w, y) + head + self.tables + (np.float64(c), part))
            return float(_rowsum(part, 1)[0])

        def parity_dot(w, image, signs, phase):
            y=cp.empty_like(w)
            part=cp.empty((nrows,2))
            _kernel('hmul_parity')(grid,blk,(w,y)+head+self.tables+(image,signs,np.int32(phase),part))
            return y,_rowsum(part,2)

        def parity_residual(w, prev, image, signs, phase):
            part = cp.empty((nrows, 2))
            _kernel('hmul_parity_residual')(grid, blk, (w,) + head + self.tables +
                                           (prev, image, signs, np.int32(phase), part))
            return _rowsum(part, 2)

        def eigen_error(w, energy):
            part = cp.empty(nrows)
            _kernel('hmul_error')(grid, blk, (w,) + head + self.tables + (np.float64(energy),part))
            return float(np.sqrt(_rowsum(part,1)[0]))

        def advance(w, prev, c, prev_b):
            coef=cp.asarray(np.stack([c,prev_b]))
            part=cp.empty((nrows,8))
            _kernel('hmul_advance')(grid,blk,(w,)+head+self.tables+(prev,coef,part))
            return _rowsum(part,8).reshape(2,2,2)

        def residual(w, wm, c, bc):
            part = cp.empty(nrows)
            _kernel('hmul_residual1')(grid, blk, (w,) + head + self.tables +
                                     (np.float64(c), np.float64(bc), wm, part))
            return float(_rowsum(part, 1)[0])

        def step(w, wm, psi, c, ac, bc, sc):
            _kernel('hmul_step1')(grid, blk, (w,) + head + self.tables +
                                  (np.float64(c), np.float64(ac), np.float64(bc), np.float64(sc), wm, psi))

        mv.parity_residual = parity_residual
        mv.parity_dot = parity_dot
        mv.eigen_error = eigen_error
        mv.advance = advance
        mv.residual = residual
        mv.gram, mv.dot, mv.step = gram, dot, step
        return mv
