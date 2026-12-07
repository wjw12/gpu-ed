"""Two orthogonal exchange-parity Lanczos chains in one real sector vector."""
import cupy as cp
import numpy as np
from scipy.linalg import eigh_tridiagonal
from .exchange import permutation, string_map


# For i < j=U(i), the parity coordinates are (x_i +/- sign*x_j)/2.
# Both entries contribute to their norm. At fixed points exactly one is nonzero.
_SRC = r"""
extern "C" __global__ void paired(double *x, const double *hx, double *other,
 const long long *urow, const long long *start, const int *len, const int *doff,
 const int *dm, const int *image, const int *par, const int *rank, const int *label,
 const long long *offset, const int *count, int S, int R, int phase, int normalize,
 double c0,double c1,double a0,double a1,double b0,double b1,double *out){
    int row=blockIdx.x, u=urow[row], n=__popc(u), l=label[image[u]];
    long long imagebase=offset[4*n+l]+(long long)rank[image[u]]*count[4*(n-S)+(l^R)];
    double s0=0,s1=0;
    for(int j=threadIdx.x;j<len[row];j+=blockDim.x){
        int d=dm[doff[row]+j];
        long long i=start[row]+j, k=imagebase+rank[image[d]];
        if(i>k) continue;
        int sign=(par[u]^par[d]^((n-S)&1)) ? -phase : phase;
        double qi=x[i], qj=x[k];
        double q0=(qi+sign*qj)*0.5, q1=(qi-sign*qj)*0.5;
        if(normalize){
            double vi=other[i], vj=other[k];
            double s=c0*(vi+sign*vj)*0.5, t=c1*(vi-sign*vj)*0.5;
            other[i]=s+t; x[i]=b0*q0+b1*q1;
            if(i!=k){other[k]=sign*(s-t); x[k]=sign*(b0*q0-b1*q1);}
            continue;
        }
        double multiplicity=(i==k ? 1.0 : 2.0);
        double hi=hx[i], hj=hx[k];
        double h0=(hi+sign*hj)*0.5, h1=(hi-sign*hj)*0.5;
        double pi=other[i], pj=other[k];
        double r0=c0*h0-a0*q0-b0*((pi+sign*pj)*0.5);
        double r1=c1*h1-a1*q1-b1*((pi-sign*pj)*0.5);
        other[i]=r0+r1;
        if(k!=i) other[k]=sign*(r0-r1);
        s0+=multiplicity*r0*r0; s1+=multiplicity*r1*r1;
    }
    if(normalize)return;
    __shared__ double temp[2][8];
    int lane=threadIdx.x%32, warp=threadIdx.x/32;
    for(int j=16;j;j/=2){
        s0+=__shfl_down_sync(0xffffffff,s0,j); s1+=__shfl_down_sync(0xffffffff,s1,j);
    }
    if(lane==0){temp[0][warp]=s0;temp[1][warp]=s1;}
    __syncthreads();
    if(threadIdx.x<2){
        double sum=0;for(int w=0;w<8;++w)sum+=temp[threadIdx.x][w];
        out[2LL*row+threadIdx.x]=sum;
    }
}
"""
_kernel = cp.RawKernel(_SRC, "paired")


# CuPy's norm can materialize x*x. The compact recurrence has room for
# exactly two excitation vectors alongside the ground state.
norm_squared = cp.ReductionKernel('float64 x', 'float64 y', 'x*x', 'a+b',
                                  'y=a', '0', 'source_norm_squared')


class UnbalancedChannels(Exception):
    """Direct QR avoids cancellation between packed channels with different norms."""


def chains(solver, sec, phase, mv, sources, check, tol, every, nmax, defl=1e-10, compact=False):
    """v0 and v1 transform with opposite parities, and H preserves each parity."""
    v0, v1 = sources()
    mf = solver.mf
    perm, gauge = permutation(solver.model)
    assert gauge == -1 and sec.R in (0, 3)
    image, parity = string_map(perm)
    rows, start, lengths, offsets, nrows, bases = mf.rows(sec)
    image, parity = cp.asarray(image), cp.asarray(parity)
    args = (rows, start, lengths, offsets, mf.dmem, image, parity,
            mf.rank, mf.lof, bases, mf.cnt, np.int32(sec.S), np.int32(sec.R), np.int32(phase))
    partial = cp.empty((nrows, 2))

    def update(q, hq, prev, c, a, b, normalize=False):
        _kernel((nrows,), (256,), (q, hq, prev, *args, np.int32(normalize), np.float64(c[0]), np.float64(c[1]),
                                  np.float64(a[0]), np.float64(a[1]),
                                  np.float64(b[0]), np.float64(b[1]), partial))
        if not normalize:
            return cp.asnumpy(partial.sum(axis=0))

    norms = np.sqrt([float(norm_squared(v)) for v in (v0, v1)])
    if not np.isfinite(norms).all():
        raise FloatingPointError("nonfinite exchange-parity source")
    threshold = defl * max(norms)
    active = norms > threshold
    q = v0
    if active[0]:
        q /= norms[0]
    else:
        q.fill(0)
    if active[1]:
        v1 /= norms[1]
        q += v1
    del v0, v1
    prev = cp.zeros_like(q)
    zero = np.zeros(2)
    beta = zero.copy()
    c = active.astype(float)
    bc = zero.copy()
    diagonal, off = [[], []], [[], []]
    last = None
    scale = 1.
    converged = False
    z = np.asarray(check)
    for step in range(1, nmax+1):
        if compact:
            a = mv.parity_residual(q, prev, image, parity, phase)
            new_beta = np.sqrt(update(q, prev, prev, np.ones(2), a, zero))
        else:
            hq, raw_dot = mv.parity_dot(q, image, parity, phase)
            a = c*c*raw_dot
            new_beta = np.sqrt(update(q, hq, prev, c, a*c, bc))
            del hq
        if not np.all(np.isfinite(a)) or not np.all(np.isfinite(new_beta)):
            raise FloatingPointError("nonfinite exchange-parity recurrence")
        scale = max(scale, np.max(abs(a)))
        for i in np.flatnonzero(active):
            if diagonal[i]:
                off[i].append(beta[i])
            diagonal[i].append(a[i])
        active &= new_beta > defl * scale
        if step % every == 0 or not any(active) or step == nmax:
            poles, weights = [], []
            values = np.zeros((len(z), 2), complex)
            for i in range(2):
                if not diagonal[i]:
                    continue
                w, vec = eigh_tridiagonal(diagonal[i], off[i])
                cols = np.zeros((len(w), 2))
                cols[:, i] = norms[i] * vec[0]
                values[:, i] = (1/(z[:, None]-w)) @ (cols[:, i]**2)
                poles.append(w)
                weights.append(cols)
            converged = not any(active) or (last is not None and
                        np.max(abs(values-last)) <= tol*np.max(abs(values)))
            if converged or step == nmax:
                break
            last = values
        if active.all() and new_beta.min() < new_beta.max()/32:
            raise UnbalancedChannels
        inverse = np.divide(1., new_beta, out=np.zeros(2), where=active)
        beta = np.where(active, new_beta, 0.)
        if compact:
            update(q, prev, prev, inverse, zero, beta, normalize=True)
        q, prev = prev, q
        bc, c = beta*c, inverse
    return dict(lam=np.concatenate(poles) if poles else np.empty(0),
                q=np.concatenate(weights) if weights else np.empty((0,2)), steps=step,
                exhausted=not any(active), converged=bool(converged), parity_chains=True)
