"""A sector-compatible normal Slater trial with a reproducible full-sector random component."""
import cupy as cp
import numpy as np


def _orbitals(solver, h):
    model = solver.model
    o = model.O
    hartree = np.zeros(model.M)
    hartree[:solver.imp.ns] = solver.imp.U/2
    eff = h + o.T @ np.diag(hartree) @ o
    energies, vectors, labels = [], [], []
    for r in range(4):
        idx = np.flatnonzero(model.labels==r)
        values, vec = np.linalg.eigh(eff[np.ix_(idx,idx)])
        basis = np.zeros((model.M,len(idx)))
        basis[idx] = vec
        energies.extend(values)
        vectors.extend(basis.T)
        labels.extend([r]*len(idx))
    order = np.argsort(energies,kind='stable')
    return np.asarray(vectors)[order].T, np.asarray(labels)[order]


def _amplitudes(basis, orbitals, n, label):
    result = np.zeros(1<<basis.M)
    strings = basis.members[n,label]
    if n==0:
        result[0]=1.
        return result
    for start in range(0,len(strings),2048):
        group=strings[start:start+2048]
        occ=np.nonzero((group[:,None]>>np.arange(basis.M)) & 1)[1].reshape(-1,n)
        result[group]=np.linalg.det(orbitals[occ,:n])
    return result


_mix = cp.RawKernel(r"""
extern "C" __global__ void mix(double *v,const long long *u,const long long *start,
 const int *length,const int *off,const int *d,const double *au,const double *ad,double noise){
    int k=blockIdx.x; double a=au[u[k]];
    for(int j=threadIdx.x;j<length[k];j+=blockDim.x){
        long long i=start[k]+j;
        v[i]=a*ad[d[off[k]+j]]+noise*v[i];
    }
}""","mix")


def trial_start(solver, sector, seed=7, noise=0.1):
    """Choose filling by the determinant's interacting expectation in the original H."""
    m = solver.model
    up, lu = _orbitals(solver,m.h_up)
    dn, ld = _orbitals(solver,m.h_dn)
    best=None
    for nu in range(m.M+1):
        nd=nu-sector.S
        if not 0 <= nd <= m.M:
            continue
        ru=int(np.bitwise_xor.reduce(lu[:nu],initial=0))
        rd=int(np.bitwise_xor.reduce(ld[:nd],initial=0))
        if ru^rd != sector.R:
            continue
        vu, vd=up[:,:nu],dn[:,:nd]
        nup=np.sum((m.O[:solver.imp.ns]@vu)**2,axis=1)
        ndn=np.sum((m.O[:solver.imp.ns]@vd)**2,axis=1)
        energy=np.sum(vu*(m.h_up@vu))+np.sum(vd*(m.h_dn@vd))+solver.imp.U@(nup*ndn)
        if best is None or energy < best[0]:
            best=(energy,nu,nd,ru,rd)
    if best is None:
        return None
    _,nu,nd,ru,rd=best
    au=cp.asarray(_amplitudes(solver.basis,up,nu,ru))
    ad=cp.asarray(_amplitudes(solver.basis,dn,nd,rd))
    u,starts,length,off,nrows,_=solver.mf.rows(sector)
    def start():
        v=cp.random.RandomState(seed).standard_normal(sector.dim)
        _mix((nrows,), (256,), (v,u,starts,length,off,solver.mf.dmem,au,ad,
                                np.float64(noise/np.sqrt(sector.dim))))
        v/=cp.linalg.norm(v)
        return v
    return start
