"""Pointwise full Nambu resolvents from low-memory scalar Lanczos quadratures."""
import cupy as cp
import numpy as np

from .basis import Sector
from .exchange import exchange_state
from .parity import norm_squared
from .solver import Solver, _lupd, cf_eval


def quadratic(mv, w, zs, every, nmax, tol):
    """Two-vector Hermitian Lanczos with the original physical source norm."""
    n2 = float(norm_squared(w))
    if not np.isfinite(n2):
        raise ValueError("nonfinite Nambu source")
    if n2 == 0.:
        return np.zeros(len(zs), complex), dict(steps=0, converged=True, norm2=0.)
    prev = cp.zeros_like(w)
    c, bc = 1/np.sqrt(n2), 0.
    diagonal, off = [], []
    scale = 1.
    last = None
    for step in range(1, nmax+1):
        a = mv.residual(w, prev, c, bc)
        b = np.sqrt(_lupd(prev, w, prev, a*c, 0.))
        if not np.isfinite(a+b):
            raise FloatingPointError("nonfinite scalar Lanczos coefficients")
        diagonal.append(a)
        scale = max(scale, abs(a))
        exhausted = b <= np.finfo(float).eps * scale
        if step % every == 0 or exhausted or step == nmax:
            values = cf_eval(n2, diagonal, off, zs)
            if exhausted or (last is not None and np.max(abs(values-last)) <= tol*np.max(abs(values))):
                return values, dict(steps=step, converged=True, norm2=n2)
            last = values
        off.append(b)
        w, prev = prev, w
        bc, c = b*c, 1/b if not exhausted else 0.
    raise RuntimeError(f"scalar Nambu resolvent did not converge after {nmax} iterations")


def fixed_grid(imp, zs, *, tol=1e-12, every=10, nmax=600, polarization=1, packed=False, rotate=False, log=print):
    """Solve the even spin-balanced sector and evaluate G at upper-half-plane zs.

    polarization = +/-1 selects independent identities for the off-diagonal
    resolvent. Each scalar quadratic form has its own convergence test. The
    result is a frequency array and does not construct a common set of poles.
    """
    zs = np.asarray(zs, complex)
    if (zs.ndim != 1 or not len(zs) or not np.isfinite(zs).all() or np.min(zs.imag) <= 0
            or polarization not in (1,-1) or every < 1 or nmax < 1 or not np.isfinite(tol) or tol <= 0):
        raise ValueError("expected finite upper-half-plane frequencies and positive solver controls")
    solver = Solver(imp, engine='fast', log=log)
    gs = solver.ground_state(0, 0)
    psi = gs.pop('psi')  # this solver and its state belong exclusively to this call
    energy = gs['E0']
    sector = solver.gs_sector
    sf, projected = solver.spin_flip(psi)
    spin_used = projected is not None
    if spin_used:
        psi = projected
    del projected
    try:
        accepted = exchange_state(solver, psi)
    except cp.cuda.memory.OutOfMemoryError:
        accepted = None
    exchange = None
    if accepted is not None:
        psi, exchange = accepted
    del accepted
    cp.get_default_memory_pool().free_all_blocks()
    blocks = np.empty((len(zs), 4, 2, 2), complex)
    records = []
    for a in range(4):
        if a == 2 and exchange is not None:
            blocks[:, a] = blocks[:, 1]
            blocks[:, a, 0, 1] *= exchange['gauge']
            blocks[:, a, 1, 0] *= exchange['gauge']
            continue
        block = np.zeros((len(zs), 2, 2), complex)
        for hole in range(1 if spin_used else 2):
            dest = Sector(solver.basis, -1 if hole else 1, a)
            mv = solver.factory(dest)
            points = energy-zs if hole else energy+zs
            if spin_used:
                points = np.r_[points, energy-zs]
            ops = (('c', 'up'), ('c+', 'dn')) if hole else (('c+', 'up'), ('c', 'dn'))
            def source(i):
                return solver._apply(psi, sector, dest, *ops[i], a)
            matrix = np.zeros((len(points), 2, 2), complex)
            opposite = exchange is not None and exchange['gauge'] == -1 and a in (0,3)
            paired_result = None
            if opposite and packed:
                from .parity import chains, UnbalancedChannels
                try:
                    paired_result = chains(solver, dest, exchange['parity'], mv,
                                           lambda: [source(0), source(1)], points,
                                           tol, every, nmax, compact=True)
                except UnbalancedChannels:
                    pass
            if paired_result is not None:
                if not paired_result['converged']:
                    raise RuntimeError("packed parity chains did not converge")
                q, lam = paired_result['q'], paired_result['lam']
                matrix[:] = [(q.T/(z-lam))@q for z in points]
                records.append(dict(irrep=a, hole=hole, source='parity pair',
                                    steps=paired_result['steps'], converged=True))
            else:
                rotation = np.array([[.6,-.8],[.8,.6]]) if rotate and not opposite else np.eye(2)

                def rotated_source(coef):
                    if coef[0] == 0:
                        v = source(1)
                        v *= coef[1]
                    else:
                        v = source(0)
                        v *= coef[0]
                        if coef[1] != 0:
                            cp.ElementwiseKernel('float64 y, float64 c', 'float64 x', 'x += c*y',
                                                 'grid_source_mix')(source(1),coef[1],v)
                    return v

                for i in range(2):
                    matrix[:, i, i], rec = quadratic(mv, rotated_source(rotation[:,i]), points, every, nmax, tol)
                    records.append(dict(irrep=a, hole=hole, source=i, **rec))
                if not opposite:
                    g, rec = quadratic(mv, rotated_source(rotation[:,0]+polarization*rotation[:,1]),
                                       points, every, nmax, tol)
                    matrix[:,0,1] = matrix[:,1,0] = polarization*(g-matrix[:,0,0]-matrix[:,1,1])/2
                    records.append(dict(irrep=a, hole=hole, source='polarized', **rec))
                matrix = rotation @ matrix @ rotation.T
            block += (-1 if hole else 1)*matrix[:len(zs)]
            if spin_used:
                mirrored = matrix[len(zs):, ::-1, ::-1].copy()
                mirrored[:,0,1] *= -1
                mirrored[:,1,0] *= -1
                block -= mirrored
        blocks[:,a] = block
        log(f'irrep {a} full grid complete')
    phi = solver.model.O[:imp.ns, :4]
    green = np.einsum('ia,ja,zabc->zbicj', phi, phi, blocks).reshape(len(zs),2*imp.ns,2*imp.ns)
    return green, dict(energy=energy, residual=gs['residual'], dimension=int(sector.dim),
                       iterations=gs['iterations'], blocks=records, spin_used=spin_used,
                       exchange=exchange, polarization=polarization, packed=packed, rotate=rotate)
