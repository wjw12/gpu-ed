"""Bath-size convergence of one fixed, analytically defined hybridization (synthetic example).

The same paired 2x2 plaquette as `prescribed_plaquette.py` (U/t = 8, mu/t = 2, t = 1,
t' = -0.3), but with a free number of bath levels in each C2v irrep, so that baths of
different size are discretizations of ONE continuum. It is a fixed-bath demonstration, not a
fitted or self-consistent (CDMFT) bath, and says nothing about a material.

Continuum. In each irrep K (cluster momenta (0,0), (0,pi), (pi,0), (pi,pi)) the normalized
cluster orbital c_K couples to a band of levels e, uniformly distributed on [-sqrt(3), sqrt(3)]:

    hybridization           V(e)   = 0.8 sqrt(2)
    anomalous hybridization D_K(e) = s_K (0.14 + 0.06 e) sqrt(2),   s_K = 0, +1, -1, 0  (d-wave-like)

Discretization. An n-point Gauss-Legendre rule (levels e_j, probability weights w_j) gives n
bath orbitals with couplings V sqrt(w_j) and D_K(e_j) sqrt(w_j). It reproduces the moments
int e^k {V^2, V D, D^2} of the hybridization function up to k = 2n-1, 2n-2, 2n-3, so a larger
n is a strictly better representation of the same function. The irreps may use different n:

    nodes (2,2,2,2) ->  8 baths      (2,4,4,2), (4,2,2,4) -> 12 baths
          (4,2,2,2), (2,2,2,4) -> 10 baths      (4,4,4,2), (2,4,4,4) -> 14 baths

An odd rule has a level exactly at e = 0, an even rule has none, and at zero temperature the two
behave differently below the level spacing. Sizes are therefore compared within the even family
above; (2,3,3,2), (3,3,3,3), (4,3,3,3) and (3,3,3,4) are included to show the difference. All sets
keep the x<->y exchange symmetry, and (n,n,n,n) is `prescribed_plaquette(n)` exactly. (4,4,4,4)
would need 16 baths, beyond one GPU.

    python examples/bath_convergence.py solve OUT_DIR --nodes 2 4 4 2      # needs a GPU; or --set 12a
    python examples/bath_convergence.py plot RESULT_DIR --out docs/bath_convergence.png
    python examples/bath_convergence.py table RESULT_DIR [--json summary.json]

`solve` writes OUT_DIR/<tag>.json with the energy, convergence records and the Lehmann poles
and weights of every irrep; `plot` and `table` need only those files (NumPy, Matplotlib).
"""
import argparse
import json
import sys
import time
from pathlib import Path

import numpy as np

from gpu_ed.impurity import Impurity

SITES = [(0, 0, 0), (1, 0, 0), (0, 1, 0), (1, 1, 0)]
HALF_WIDTH = np.sqrt(3.0)
V0, D0, D1 = 0.8 * np.sqrt(2.0), 0.14 * np.sqrt(2.0), 0.06 * np.sqrt(2.0)
MU, T, TP = 2.0, 1.0, -0.3
IRREPS = [(0, 0), (0, 1), (1, 0), (1, 1)]             # (px, py): builder order
NAMES = ['(0,0)', '(0,π)', '(π,0)', '(π,π)']          # cluster momentum of each irrep, builder order
ETA = 0.1
REAL_GRID = np.round(np.arange(-4.0, 4.0 + 1e-9, 0.1), 10)   # convergence is tested here at ETA
CHECK = [0.05, 0.2, 1.0, 5.0]
# Every set keeps the x<->y exchange symmetry. EVEN: two or four levels in each irrep (no level at zero);
# the others put a level at e = 0 in the irreps with three.
SETS = {'8': (2, 2, 2, 2), '10a': (4, 2, 2, 2), '10b': (2, 2, 2, 4), '12a': (2, 4, 4, 2), '12b': (4, 2, 2, 4),
        '14a': (4, 4, 4, 2), '14b': (2, 4, 4, 4),
        '10-odd': (2, 3, 3, 2), '12-odd': (3, 3, 3, 3), '13a': (4, 3, 3, 3), '13b': (3, 3, 3, 4)}


def sign(k):
    px, py = IRREPS[k]
    return py - px


def solver_label(k):
    px, py = IRREPS[k]
    return px | (py << 1)                              # solver convention: bit 0 x-odd, bit 1 y-odd


def pattern(k):
    px, py = IRREPS[k]
    return np.array([(-1) ** (x * px + y * py) for x, y, _ in SITES])


def rule(n):
    """Levels and probability weights of the n-point rule for the uniform band."""
    e, w = np.polynomial.legendre.leggauss(n)
    return e * HALF_WIDTH, w / 2.0


def cluster_hopping():
    return np.array([[-MU, -T, -T, -TP], [-T, -MU, -TP, -T], [-T, -TP, -MU, -T], [-TP, -T, -T, -MU]])


def discretized_plaquette(nodes=(3, 3, 3, 3), U=8.0):
    """Impurity with nodes[k] Gauss-Legendre bath levels in irrep k (order of IRREPS)."""
    nodes = tuple(int(n) for n in nodes)
    if len(nodes) != 4 or min(nodes) < 1:
        raise ValueError('need four positive node counts')
    nb = sum(nodes)
    M = 4 + nb
    h = np.zeros((M, M))
    pair = np.zeros((M, M))
    h[:4, :4] = cluster_hopping()
    labels = []
    b = 4
    for k, n in enumerate(nodes):
        for e, w in zip(*rule(n)):
            scale = np.sqrt(w) * pattern(k) / 2.0      # pattern / 2 is the normalized cluster orbital
            h[b, b] = e
            h[:4, b] = h[b, :4] = V0 * scale
            pair[:4, b] = pair[b, :4] = sign(k) * (D0 + D1 * e) * scale
            labels.append(solver_label(k))
            b += 1
    return Impurity(4, nb, h, h.copy(), pair, np.full(4, U), SITES, bath_labels=labels)


def bath_energy(nodes):
    """Ground energy of the decoupled bath (both spins): the part of E0 that is not an impurity property."""
    return float(sum(2.0 * e[e < 0].sum() for e in (rule(n)[0] for n in nodes)))


def cluster_nambu(k):
    """2x2 Nambu matrix of the isolated cluster orbital k at U = 0, basis (c_K,up, c+_K,dn)."""
    v = pattern(k) / 2.0
    eps = float(v @ cluster_hopping() @ v)
    return np.diag([eps, -eps])


def _couplings(k):
    """Polynomial coefficients in e (constant, linear) of the Nambu coupling vectors of a level at e:
    a(e) to the level itself (pole at +e) and b(e) to its hole partner (pole at -e)."""
    a = np.array([[V0, 0.0], [sign(k) * D0, sign(k) * D1]])
    return a, np.array([a[1], -a[0]])


def hybridization(k, zs, n=None):
    """2x2 Nambu hybridization function of irrep k at each z: n-point rule, or the continuum (n=None,
    closed form; z off the real segment [-sqrt(3), sqrt(3)])."""
    zs = np.asarray(zs, complex)
    a, b = _couplings(k)
    if n is not None:
        e, w = rule(n)
        av, bv = a[:, :1] + a[:, 1:] * e, b[:, :1] + b[:, 1:] * e
        return (np.einsum('in,jn,zn->zij', av, av, w / (zs[:, None] - e))
                + np.einsum('in,jn,zn->zij', bv, bv, w / (zs[:, None] + e)))
    out = np.zeros((len(zs), 2, 2), complex)
    L = np.log((zs + HALF_WIDTH) / (zs - HALF_WIDTH)) / (2 * HALF_WIDTH)      # int rho(e) / (z - e)
    z = zs[:, None, None]
    for c, s in ((a, 1.0), (b, -1.0)):                 # the pole at -e is the pole at +e of the mirrored band
        c = c * np.array([1.0, s])
        c0, c2 = np.outer(c[:, 0], c[:, 0]), np.outer(c[:, 1], c[:, 1])
        c1 = np.outer(c[:, 0], c[:, 1]) + np.outer(c[:, 1], c[:, 0])
        # int rho A(e)/(z-e) = A(z) L(z) - int rho (A(e)-A(z))/(e-z), with mean(e) = 0
        out += (c0 + c1 * z + c2 * z * z) * L[:, None, None] - (c1 + c2 * z)
    return out


def noninteracting_green(k, zs, n=None):
    """Exact U = 0 Green function of irrep k for the n-point bath or the continuum."""
    zs = np.asarray(zs, complex)
    return np.linalg.inv(zs[:, None, None] * np.eye(2) - cluster_nambu(k) - hybridization(k, zs, n))


# ---------------------------------------------------------------------------------------------
# Analysis of a solved record (poles W and weights q of each irrep, solver label order)
# ---------------------------------------------------------------------------------------------

def load(path):
    rec = json.loads(Path(path).read_text())
    rec['blocks'] = {int(a): (np.array(v['W']), np.array(v['q'])) for a, v in rec['blocks'].items()}
    return rec


def green(rec, k, zs):
    """Interacting 2x2 Nambu Green function of irrep k (builder order) at each z."""
    W, q = rec['blocks'][solver_label(k)]
    zs = np.asarray(zs, complex)
    return np.einsum('ni,nj,zn->zij', q, q, 1.0 / (zs[:, None] - W))


def self_energy(rec, k, zs):
    """Sigma = G0^-1 - G^-1 with the record's own discrete bath, without the Hartree shift removed."""
    zs = np.asarray(zs, complex)
    g0inv = zs[:, None, None] * np.eye(2) - cluster_nambu(k) - hybridization(k, zs, rec['nodes'][k])
    return g0inv - np.linalg.inv(green(rec, k, zs))


def observables(rec):
    """Static cluster observables from the Lehmann form (T = 0: poles below zero are occupied)."""
    occ = {}
    for k in range(4):
        W, q = rec['blocks'][solver_label(k)]
        occ[k] = q[W < 0].T @ q[W < 0]                 # [[<c+_up c_up>, <c_dn c_up>], [., 1 - <c+_dn c_dn>]]
    density = sum(occ[k][0, 0] + 1.0 - occ[k][1, 1] for k in range(4)) / 4.0
    pair = [occ[k][0, 1] for k in range(4)]            # <c_K,dn c_K,up>
    zs = 1j * np.array([0.05])
    out = dict(E0=rec['E0'], E_bath=bath_energy(rec['nodes']), density=float(density),
               pair_K=[float(p) for p in pair],
               # nearest-neighbour bond amplitude (x bond minus y bond) / 2
               d_wave=float((pair[1] - pair[2]) / 4.0),
               sigma_anomalous=float(self_energy(rec, 2, zs)[0, 0, 1].real),
               weight_sum_error=float(max(abs(q.T @ q - np.eye(2)).max() for _, q in rec['blocks'].values())))
    out['E_imp'] = out['E0'] - out['E_bath']
    for k in range(4):
        W, q = rec['blocks'][solver_label(k)]
        big = q[:, 0] ** 2 > 1e-3                      # first electron pole on each side with visible weight
        out[f'gap_{k}'] = [float(W[big & (W < 0)].max()), float(W[big & (W > 0)].min())]
    return out


def matsubara(beta=50.0, n=200):
    return (2 * np.arange(n) + 1) * np.pi / beta


def distance(a, b, beta=50.0):
    """max over irreps, Nambu components and Matsubara points (fictitious beta) of |G_a - G_b|."""
    zs = 1j * matsubara(beta)
    return float(max(abs(green(a, k, zs) - green(b, k, zs)).max() for k in range(4)))


def spectral_distance(a, b, eta=ETA, grid=None):
    """max over irreps and the real grid of |A_a - A_b| (electron part, broadening eta)."""
    zs = (REAL_GRID if grid is None else grid) + 1j * eta
    return float(max(abs(green(a, k, zs)[:, 0, 0].imag - green(b, k, zs)[:, 0, 0].imag).max() for k in range(4)) / np.pi)


def is_even(rec):
    return all(n % 2 == 0 for n in rec['nodes'])


def records(folder):
    recs = [load(p) for p in sorted(Path(folder).glob('**/*.json')) if '"blocks"' in p.read_text()]
    return sorted(recs, key=lambda r: (not is_even(r), r['nb'], r['nodes']))


def table(recs, out=sys.stdout):
    ref = [r for r in recs if is_even(r)][-1]
    print(f'Differences are taken against nodes {",".join(map(str, ref["nodes"]))}.\n', file=out)
    print('| baths | levels per irrep | level at 0 | sector dimension | E0 / t | E_imp / t | density | d-wave amplitude | '
          'anomalous Σ(0.05i) / t | first (π,0) pole / t | max ΔG(iω) t | max ΔA(ω) t | converged |', file=out)
    print('|---:|---|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|---|', file=out)
    for r in recs:
        o = observables(r)
        print(f'| {r["nb"]} | {",".join(map(str, r["nodes"]))} | {"no" if is_even(r) else "yes"} | {r["dimension"]:,} | '
              f'{o["E0"]:.10f} | {o["E_imp"]:.4f} | {o["density"]:.4f} | {o["d_wave"]:.5f} | {o["sigma_anomalous"]:.4f} | '
              f'{o["gap_2"][1]:.3f} | {distance(r, ref):.3f} | {spectral_distance(r, ref):.3f} | '
              f'{"yes" if r["converged"] else "NO"} |', file=out)


# ---------------------------------------------------------------------------------------------
# Figure
# ---------------------------------------------------------------------------------------------

CURVES = [((2, 2, 2, 2), '#f47230', '-'), ((2, 4, 4, 2), '#00b894', '-'), ((4, 4, 4, 2), '#257de0', '-'),
          ((2, 4, 4, 4), '#ee7fac', '-'), ((3, 3, 3, 3), '#8a8a8a', '--')]


def plot(recs, path, eta=ETA):
    import matplotlib
    matplotlib.use('Agg')
    import matplotlib.pyplot as plt

    plt.rcParams.update({'axes.spines.top': False, 'axes.spines.right': False, 'axes.edgecolor': '#9c9c9c',
                         'xtick.color': '#6b6b6b', 'ytick.color': '#6b6b6b', 'font.size': 10})
    by_nodes = {tuple(r['nodes']): r for r in recs}
    shown = [(by_nodes[n], dict(color=c, ls=ls, lw=2.0 if ls == '-' else 1.4,
                                label=f'{sum(n)} baths ({",".join(map(str, n))})' + ('' if ls == '-' else ', level at 0')))
             for n, c, ls in CURVES if n in by_nodes]
    w = np.linspace(-3.0, 3.0, 1201)
    wn = matsubara(n=60)
    fig, ax = plt.subplots(2, 3, figsize=(15, 8.4), constrained_layout=True)
    for col, k in enumerate((2, 0, 3)):
        for r, st in shown:
            ax[0, col].plot(w, -green(r, k, w + 1j * eta)[:, 0, 0].imag / np.pi, **st)
        ax[0, col].set(title=f'Spectral function, cluster momentum {NAMES[k]}', xlabel='ω / t', xlim=(w[0], w[-1]))
        ax[0, col].set_ylim(bottom=0)
        ax[0, col].axvline(0, color='#d9d9d9', lw=0.8, zorder=0)
    ax[0, 0].set_ylabel(f'A(ω) t,  broadening η = {eta} t')
    ax[0, 1].legend(fontsize=8.5, frameon=False, loc='upper right')
    for r, st in shown:
        ax[1, 0].plot(wn, green(r, 2, 1j * wn)[:, 0, 1].real, **st)
    ax[1, 0].set(title=f'Anomalous Green function, {NAMES[2]}', xlabel='Matsubara frequency ω / t', ylabel='Re F(iω) t', xlim=(0, 3))
    ax[1, 0].axhline(0, color='#d9d9d9', lw=0.8, zorder=0)
    panels = ((ax[1, 1], lambda o: o['gap_2'][1], f'Lowest {NAMES[2]} excitation', 'pole position / t'),
              (ax[1, 2], lambda o: o['d_wave'], 'd-wave pair amplitude on a bond', '(⟨c c⟩ x-bond − y-bond) / 2'))
    for a, f, title, ylabel in panels:
        for even, marker in ((True, dict(marker='o', color='#257de0')), (False, dict(marker='o', mfc='white', color='#8a8a8a'))):
            sel = [r for r in recs if is_even(r) == even]
            count = {}
            for r in sel:
                count[r['nb']] = count.get(r['nb'], 0) + 1
            seen, xs = {}, []
            for r in sel:                               # variants of one size side by side
                seen[r['nb']] = seen.get(r['nb'], -1) + 1
                xs.append(r['nb'] + 0.5 * (seen[r['nb']] - (count[r['nb']] - 1) / 2))
            a.plot(xs, [f(observables(r)) for r in sel], ls='', ms=8, mew=1.6,
                   label='2 or 4 levels in every irrep' if even else 'a level at 0 in some irrep', **marker)
            for x, r in zip(xs, sel):
                a.annotate(''.join(map(str, r['nodes'])), (x, f(observables(r))), textcoords='offset points',
                           xytext=(0, 8), ha='center', fontsize=6.5, color='#6b6b6b')
        a.set(title=title, xlabel='bath orbitals', ylabel=ylabel, xlim=(7.3, 14.9), xticks=[8, 10, 12, 13, 14])
        a.set_ylim(bottom=0)
        a.margins(y=0.18)
    ax[1, 1].legend(fontsize=8.5, frameon=False, loc='lower left')
    fig.suptitle('One fixed synthetic hybridization discretized into 8 to 14 bath orbitals (U = 8 t, exact ED, not self-consistent)',
                 fontsize=12)
    Path(path).parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(path, dpi=140)
    return path


# ---------------------------------------------------------------------------------------------
# Solve (GPU)
# ---------------------------------------------------------------------------------------------

def solve(a):
    import cupy as cp
    from gpu_ed import Solver
    nodes = SETS[a.set] if a.set else tuple(a.nodes)
    tag = a.tag or 'nodes-' + ''.join(map(str, nodes))
    imp = discretized_plaquette(nodes, a.U)
    start = time.perf_counter()
    log = []
    s = Solver(imp, engine='fast', log=lambda m: (log.append(m), print(m, flush=True)))
    gs = s.ground_state(0, 0)
    L = s.lehmann(CHECK, real_grid=REAL_GRID, eta=ETA, tol=a.tol, nmax=a.nmax, every=a.every)
    cp.cuda.Device().synchronize()
    blocks = {}
    for k, (W, q) in L['blocks'].items():
        keep = abs(q).max(axis=1) > 1e-12              # weights below this change G by less than 1e-22
        blocks[int(k)] = dict(W=W[keep].tolist(), q=q[keep].tolist())
    props = cp.cuda.runtime.getDeviceProperties(cp.cuda.Device().id)
    rec = dict(tag=tag, nodes=list(nodes), nb=imp.nb, U=a.U, eta=ETA, tol=a.tol, nmax=a.nmax, every=a.every,
               real_grid=[REAL_GRID[0], REAL_GRID[-1], len(REAL_GRID)], check=CHECK,
               dimension=int(s.gs_sector.dim), E0=float(gs['E0']), E1=gs['E1'], residual=float(gs['residual']),
               ground_iterations=int(gs['iterations']), converged=bool(all(i['converged'] for i in L['info'])),
               info=L['info'], spin_flip_used=bool(L['spin_flip'].get('used')),
               lehmann_steps=int(sum(i['steps'] for i in L['info'] if not i.get('derived'))),
               seconds_total=time.perf_counter() - start, seconds_ground=s.timing.get('ground_state'),
               seconds_lehmann=s.timing.get('lehmann'), gpu=props['name'].decode(),
               pool_held_gib=cp.get_default_memory_pool().total_bytes() / 2**30, blocks=blocks, log=log)
    a.out.mkdir(parents=True, exist_ok=True)
    (a.out / f'{tag}.json').write_text(json.dumps(rec, default=lambda v: v.item() if hasattr(v, 'item') else str(v)) + '\n')
    print(json.dumps({k: rec[k] for k in ('tag', 'nb', 'dimension', 'E0', 'residual', 'converged', 'lehmann_steps',
                                          'seconds_total', 'pool_held_gib', 'gpu')}), flush=True)
    return 0 if rec['converged'] else 2


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    sub = ap.add_subparsers(dest='cmd', required=True)
    p = sub.add_parser('solve')
    p.add_argument('out', type=Path)
    g = p.add_mutually_exclusive_group(required=True)
    g.add_argument('--nodes', type=int, nargs=4, help='bath levels in the irreps (0,0), (0,pi), (pi,0), (pi,pi)')
    g.add_argument('--set', choices=sorted(SETS))
    p.add_argument('--U', type=float, default=8.0)
    p.add_argument('--tol', type=float, default=1e-8, help='relative change of G between convergence tests')
    p.add_argument('--every', type=int, default=20, help='Krylov steps between convergence tests')
    p.add_argument('--nmax', type=int, default=2000)
    p.add_argument('--tag')
    p = sub.add_parser('plot')
    p.add_argument('results', type=Path)
    p.add_argument('--out', type=Path, default=Path('docs/bath_convergence.png'))
    p = sub.add_parser('table')
    p.add_argument('results', type=Path)
    p.add_argument('--json', type=Path, help='also write the observables and run records without the poles')
    a = ap.parse_args()
    if a.cmd == 'solve':
        return solve(a)
    recs = records(a.results)
    if a.cmd == 'plot':
        print(plot(recs, a.out))
    table(recs)
    if a.cmd == 'table' and a.json:
        keep = ('tag', 'nodes', 'nb', 'U', 'eta', 'tol', 'every', 'dimension', 'E1', 'residual', 'ground_iterations',
                'converged', 'lehmann_steps', 'seconds_total', 'seconds_ground', 'seconds_lehmann', 'gpu', 'pool_held_gib')
        a.json.parent.mkdir(parents=True, exist_ok=True)
        a.json.write_text(json.dumps([dict({k: r.get(k) for k in keep}, **observables(r)) for r in recs], indent=1) + '\n')
    return 0


if __name__ == '__main__':
    sys.exit(main())
