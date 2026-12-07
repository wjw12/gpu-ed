"""Unnormalised two-column block Lanczos. A fresh source permits rank-deflation fallback."""
import numpy as np
import cupy as cp
from scipy.linalg import eig_banded


class DirectBandRequired(Exception):
    """The residual needs rank-revealing QR or more local orthogonalisation."""


_UPDATE = cp.RawKernel(r"""
extern "C" __global__ void update(double2 *p,const double2 *w,long long n,
 const double *coef, double *parts){
    double sums[8]={};
    for(long long i=(long long)blockIdx.x*blockDim.x+threadIdx.x; i<n;
        i+=(long long)gridDim.x*blockDim.x){
        double2 raw=w[i], r=p[i];
        double x=r.x-(raw.x*coef[0]+raw.y*coef[2]);
        double y=r.y-(raw.x*coef[1]+raw.y*coef[3]);
        p[i]=make_double2(x,y);
        sums[0]+=raw.x*x; sums[1]+=raw.x*y; sums[2]+=raw.y*x; sums[3]+=raw.y*y;
        sums[4]+=x*x; sums[5]+=x*y; sums[6]+=y*x; sums[7]+=y*y;
    }
    __shared__ double s[8][8];
    int warp=threadIdx.x/32, lane=threadIdx.x%32;
    for(int m=0;m<8;m++){
        for(int d=16;d;d/=2) sums[m]+=__shfl_down_sync(0xffffffff,sums[m],d);
        if(!lane)s[warp][m]=sums[m];
    }
    __syncthreads();
    if(threadIdx.x<8){
        double val=0;
        for(int k=0;k<8;k++)val+=s[k][threadIdx.x];
        parts[(long long)blockIdx.x*8+threadIdx.x]=val;
    }
}""", "update")


def _factor(gram, threshold):
    gram = (gram+gram.T)/2
    if not np.isfinite(gram).all():
        raise DirectBandRequired("nonfinite residual Gram")
    bounds = np.linalg.eigvalsh(gram)
    if bounds[0] <= max(threshold**2, 1e-5*bounds[-1]):
        raise DirectBandRequired("rank or conditioning")
    b = np.linalg.cholesky(gram).T
    return b, np.linalg.inv(b), np.sqrt(bounds[0])


def _poles(diagonal, lower, b0):
    # The lower-band array has three subdiagonals for a two-column block.
    n = 2*len(diagonal)
    band = np.zeros((4,n))
    for j,a in enumerate(diagonal):
        k=2*j
        band[0,k:k+2]=a.diagonal()
        band[1,k]=a[1,0]
        if j<len(lower):
            b=lower[j]
            band[1,k+1]=b[0,1]
            band[2,k:k+2]=b.diagonal()
            band[3,k]=b[1,0]
    lam, u = eig_banded(band,lower=True,check_finite=False)
    return lam, u[:2,:].T @ b0


def run(mv, v, check, every, tol, nmax, defl=1e-10):
    from .solver import _gram
    gram = _gram(v,v)
    b0, c, _ = _factor(gram, defl*np.sqrt(max(0.,gram.diagonal().max())))
    w = v
    del v
    prev = cp.zeros_like(w)
    cp_prev_b = np.zeros((2,2))
    sm = cp.cuda.Device().attributes['MultiProcessorCount']
    from cupy.cuda import driver
    residency = driver.occupancyMaxActiveBlocksPerMultiprocessor(_UPDATE.kernel.ptr,256,0)
    grid = max(1,residency)*sm
    parts = cp.empty((grid,8))
    diagonal, lower = [], []
    last = None
    scale = 1.
    corrections = 0
    points = np.asarray(check)
    def update(coef):
        _UPDATE((grid,),(256,),(prev,w,np.int64(len(w)),cp.asarray(np.ascontiguousarray(coef)),parts))
        cross, gram = cp.asnumpy(parts.sum(axis=0)).reshape(2,2,2)
        return c.T@cross, gram
    for step in range(1,nmax+1):
        a, norm = mv.advance(w, prev, c, cp_prev_b)
        if not np.max(abs(norm-np.eye(2))) < 1e-12:
            raise DirectBandRequired("measured normalization")
        a = (a+a.T)/2
        scale = max(scale,np.max(abs(np.linalg.eigvalsh(a))))
        cross, gram = update(c@a)
        b, cn, smallest = _factor(gram, defl*scale)
        if np.max(abs(cross)) > 1e-14*smallest:
            cross, gram = update(c@cross)
            b, cn, smallest = _factor(gram, defl*scale)
            corrections += 1
            if np.max(abs(cross)) > 1e-12*smallest:
                raise DirectBandRequired("measured overlap")
        diagonal.append(a)
        if step%every==0 or step==nmax:
            lam, q = _poles(diagonal,lower,b0)
            values=np.array([(q.T/(z-lam))@q for z in points])
            converged=last is not None and np.max(abs(values-last)) <= tol*np.max(abs(values))
            if converged or step==nmax:
                return dict(lam=lam,q=q,steps=step,converged=bool(converged),exhausted=False,
                            two_blocks=True,local_corrections=corrections)
            last=values
        lower.append(b)
        cp_prev_b=c @ b.T
        c=cn
        prev,w=w,prev
