"""Locally optimal preconditioned conjugate gradients for one sector ground state."""
import cupy as cp
from cupy.cuda import driver
import numpy as np

from .slater import trial_start
from .parity import norm_squared

_SOURCE = r"""
extern "C" __global__ void diag(double *z,const long long* rows,const long long* start,
 const int* len,const int* off,const int* dm,const double* du,const double* dd,const double* wt,int bits){
    int k=blockIdx.x,u=rows[k],mask=(1<<bits)-1;
    for(int j=threadIdx.x;j<len[k];j+=blockDim.x){
        int d=dm[off[k]+j];
        z[start[k]+j]=du[u]+dd[d]+wt[((u&mask)<<bits)|(d&mask)];
    }
}
extern "C" __global__ void work(double *x,double *hx,double *p,double *hp,double *r,double *hr,
 const double* diag,long long n,double E,const double* c,int mode,double *out){
    double sum[10]={};
    for(long long i=(long long)blockIdx.x*blockDim.x+threadIdx.x;i<n;i+=(long long)gridDim.x*blockDim.x){
        double v=x[i], h=hx[i], pv=p[i],d=hp[i];
        if(!mode){
            double e=h-E*v;
            double y=e/(fabs(diag[i]-E)+0.25);
            r[i]=y;
            sum[0]+=y*v; sum[1]+=y*pv; sum[2]+=y*y; sum[3]+=e*e;
            sum[4]+=v*v; sum[5]+=v*pv; sum[6]+=pv*pv;
            sum[7]+=v*e; sum[8]+=pv*e; sum[9]+=pv*(d-E*pv);
        } else if(mode==1){
            double y=(r[i]-c[0]*v-c[1]*pv)*c[2];
            r[i]=y;
            sum[0]+=y*(h-E*v); sum[1]+=y*(d-E*pv);
            sum[2]+=y*y; sum[3]+=y*v; sum[4]+=y*pv;
        } else {
            double rv=r[i], hv=hr[i];
            x[i]=c[0]*v+c[1]*pv+c[2]*rv; p[i]=c[3]*v+c[4]*pv+c[5]*rv;
            hx[i]=c[0]*h+c[1]*d+c[2]*hv; hp[i]=c[3]*h+c[4]*d+c[5]*hv;
        }
    }
    if(mode==2)return;
    __shared__ double part[10][8];int lane=threadIdx.x%32,warp=threadIdx.x/32;
    for(int j=0;j<10;++j){
        for(int o=16;o;o/=2)sum[j]+=__shfl_down_sync(0xffffffff,sum[j],o);
        if(lane==0)part[j][warp]=sum[j];
    }
    __syncthreads();
    if(threadIdx.x<10){
        double t=0;for(int w=0;w<8;++w)t+=part[threadIdx.x][w];
        out[(long long)blockIdx.x*10+threadIdx.x]=t;
    }
}"""


_module = cp.RawModule(code=_SOURCE)


def ground(solver, sector, maxiter=400, tolerance=1e-10):
    """Minimize the Ritz value on span{x, previous direction, preconditioned residual}.

    Keep H times each direction so that an iteration needs one new H product.
    The actual eigenpair residual and Rayleigh quotient are remeasured at exit.
    The positive diagonal preconditioner changes the search direction only.
    """
    mv = solver.factory(sector)
    initial = trial_start(solver, sector)
    if initial is None:
        x = cp.random.RandomState(7).standard_normal(sector.dim)
        x /= cp.sqrt(norm_squared(x))
    else:
        x = initial()
    hx = mv(x)
    energy = float(cp.dot(x, hx))
    p, hp = cp.zeros_like(x), cp.zeros_like(x)
    r, hr, diagonal = cp.empty_like(x), cp.empty_like(x), cp.empty_like(x)
    rows, starts, lengths, offsets, count, _ = solver.mf.rows(sector)
    _module.get_function('diag')((count,), (256,), (diagonal, rows, starts, lengths, offsets,
        solver.mf.dmem, *solver.fmf.tables[:3], np.int32(solver.fmf.stats['wbits'])))
    work = _module.get_function('work')
    sm = cp.cuda.Device().attributes['MultiProcessorCount']
    occupancy = driver.occupancyMaxActiveBlocksPerMultiprocessor(work.kernel.ptr, 256, 0)
    blocks = sm * max(1, occupancy)
    parts = cp.empty((blocks, 10))
    args = (x, hx, p, hp, r, hr, diagonal, np.int64(sector.dim))

    def update(mode, coefficients):
        work((blocks,), (256,), (*args, np.float64(energy), cp.asarray(coefficients),
                                np.int32(mode), parts))
        if mode != 2:
            return cp.asnumpy(parts.sum(axis=0))

    iteration = 0
    for iteration in range(maxiter):
        rx, rp, rr, residual2, xx, xp, pp, hxx, hpx, hpp = update(0, np.zeros(3))
        if not np.isfinite(residual2):
            raise FloatingPointError("nonfinite preconditioned ground-state residual")
        if residual2 < tolerance**2:
            break
        metric = np.array([[xx, xp], [xp, pp]])
        coefficients = np.array([rx/xx, 0.]) if iteration == 0 else np.linalg.solve(metric, [rx,rp])
        perpendicular = rr - coefficients @ [rx,rp]
        if perpendicular <= np.finfo(float).eps * rr:
            break
        hxr, hpr, grr, gxr, gpr = update(1, np.r_[coefficients, 1/np.sqrt(perpendicular)])[:5]
        hrr = mv.dot(r, 1., hr) - energy*grr
        projected = np.array([[hxx,hpx,hxr], [hpx,hpp,hpr], [hxr,hpr,hrr]])
        overlap = np.array([[xx,xp,gxr], [xp,pp,gpr], [gxr,gpr,grr]])
        active = [0,2] if iteration == 0 else [0,1,2]
        index = np.ix_(active, active)
        lower = np.linalg.cholesky(overlap[index])
        inverse = np.linalg.inv(lower)
        eigenvalues, vectors = np.linalg.eigh(inverse @ projected[index] @ inverse.T)
        v = vectors[:,0]
        if v[0] < 0:
            v = -v
        sine = np.linalg.norm(v[1:])
        if sine == 0:
            break
        # In orthonormal coordinates old x lies along the first Cholesky axis.
        # Retain the perpendicular in its plane with the new Ritz vector.
        u = np.r_[-sine, v[0]*v[1:]/sine]
        rotate = np.zeros((2,3))
        rotate[:,active] = np.stack([v,u]) @ inverse
        update(2, rotate.ravel())
        energy += eigenvalues[0]
    # Rebuild Hx from the normalized final vector. Cached products drift at
    # roundoff over the many rotations and must not certify the eigenpair.
    x /= cp.sqrt(norm_squared(x))
    energy = mv.dot(x, 1., hx)
    residual = mv.eigen_error(x, energy)
    return dict(E0=energy, E1=None, psi=x, iterations=iteration+1, residual=residual,
                slater_start_used=initial is not None, converged=bool(residual < tolerance))
