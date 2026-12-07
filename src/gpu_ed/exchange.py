"""Exact exchange of x-odd and y-odd one-particle irreps, with a Nambu gauge.

A product-state permutation commutes with H only if it preserves both spin
hoppings and W and maps Delta to itself or its negative (a down-spin gauge).
A degenerate or symmetry-broken starting state must be tested separately.
"""
import cupy as cp
import numpy as np


def permutation(model):
    p = np.arange(model.M)
    x = np.flatnonzero(model.labels == 1)
    y = np.flatnonzero(model.labels == 2)
    if len(x) != len(y):
        return None
    p[x], p[y] = y, x
    ix = np.ix_(p,p)
    if not all(np.array_equal(h, h[ix]) for h in (model.h_up, model.h_dn)):
        return None
    w = {(a,b,c,d):v for a,b,c,d,v in model.W}
    if any(w.get(tuple(p[i] for i in key)) != v for key,v in w.items()):
        return None
    for gauge in (1,-1):
        if np.array_equal(model.D[ix], gauge*model.D):
            return p, gauge
    return None


def string_map(p):
    strings = np.arange(1 << len(p), dtype=np.int32)
    image = np.zeros_like(strings)
    parity = np.zeros_like(strings)
    for i, dst in enumerate(p):
        occupied = (strings >> i) & 1
        # Previously moved, occupied orbitals above dst cross this one.
        parity ^= occupied * (np.bitwise_count(image >> (int(dst)+1)) & 1)
        image |= occupied << dst
    return image, parity


_check = cp.RawKernel(r"""
extern "C" __global__ void check(const double *psi, const long long *urow,
 const long long *start, const int *length, const int *doff, const int *dm,
 const int *image, const int *parity, const int *rank, const int *label,
 const long long *offset, const int *count, int R, int negative, int phase, double scale, double *out) {
    int k=blockIdx.x, u=urow[k], t=threadIdx.x;
    int a=image[u], n=__popc(u), l=label[a];
    long long base=offset[4*n+l]+(long long)rank[a]*count[4*n+(R^l)];
    double minus=0., plus=0.;
    for(int j=t;j<length[k];j+=blockDim.x){
        int d=dm[doff[k]+j];
        double v=psi[start[k]+j], w=psi[base+rank[image[d]]];
        if(parity[u]^parity[d]^(negative & (n&1))) w=-w;
        if (phase) out[start[k]+j]=(v+phase*w)*scale;
        else { minus+=(v-w)*(v-w); plus+=(v+w)*(v+w); }
    }
    if (phase) return;
    __shared__ double m[128], p[128];
    m[t]=minus;p[t]=plus;__syncthreads();
    for(int i=64;i>0;i>>=1){
        if(t<i){m[t]+=m[t+i];p[t]+=p[t+i];} __syncthreads();
    }
    if(t==0){out[2LL*k]=m[0];out[2LL*k+1]=p[0];}
}
""","check")


def exchange_state(solver, psi):
    """Project an already definite-parity state and check its physical residual."""
    sec = solver.gs_sector
    if sec.S != 0 or sec.R not in (0,3):
        return None
    transform = permutation(solver.model)
    if transform is None:
        return None
    perm, gauge = transform
    image, parity = string_map(perm)
    mf = solver.mf
    rows, start, length, doff, nrows, offset = mf.rows(sec)
    sums = cp.empty((nrows,2))
    args = (psi, rows, start, length, doff, mf.dmem, cp.asarray(image),
            cp.asarray(parity), mf.rank, mf.lof, offset, mf.cnt, np.int32(sec.R),
            np.int32(gauge < 0))
    _check((nrows,), (128,), (*args, np.int32(0), np.float64(0), sums))
    norms = np.sqrt(cp.asnumpy(sums.sum(axis=0)))
    if not np.isfinite(norms).all() or norms.min() > 1e-10 or norms.max() == 0:
        return None
    phase = 1 if norms[0] <= norms[1] else -1
    projected = cp.empty_like(psi)
    _check((nrows,), (128,), (*args, np.int32(phase), np.float64(1/norms.max()), projected))
    residual = solver.factory(sec).eigen_error(projected, solver.gs['E0'])
    if not np.isfinite(residual) or residual >= 1e-8:
        return None
    return projected, dict(gauge=gauge, parity=phase, asymmetry=float(norms.min()),
                           residual=residual)
