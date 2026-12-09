# gpu-ed

`gpu-ed` is an exact-diagonalisation impurity solver for superconducting 2×2 plaquette
problems in cluster dynamical mean-field theory (CDMFT). It runs on NVIDIA GPUs and
gives two outputs:
- the exact interacting ground state;
- the full 8×8 Nambu cluster Green function, normal and anomalous, as a Lehmann pole
  expansion.

Exact-diagonalisation studies of the superconducting plaquette have used 8 bath
orbitals, a limit set by computing resources ([references](docs/references.md)).
`gpu-ed` solves the same problem exactly with 12, 13 and 14 bath orbitals on one GPU.
That makes the bath-size error something you can measure rather than assume.

## Headline results

Full solves (ground state plus every Green-function block, converged to 10⁻¹²) of the
analytic test plaquette in [`examples/prescribed_plaquette.py`](examples/prescribed_plaquette.py)
(U = 8t, t′ = −0.3t, d-wave pairing in the bath):

| Bath orbitals | States (C2v sector, Sz = 0) | GPU | Full solve | GPU memory (CuPy pool) |
|---:|---:|---|---:|---:|
| 12 | 150,279,750 | H100 80GB | **8.4 s** | 9.6 GiB |
| 12 | 150,279,750 | L4 24GB | 62 s | 9.6 GiB |
| 13 | 583,420,860 | H100 80GB | **70 s** | 37.5 GiB |
| 14 | 2,268,821,720 | B200 180GB | **5 min 35 s** | 98 GiB |

The 12-bath times are warm medians with `--bath-rotation --preconditioned`. The 13- and
14-bath times are single cold runs of the default solver.

- **Accuracy.**
  - Energies agree across GPU types and solver modes to 1.4×10⁻¹⁴ t.
  - Green functions agree to 1.9×10⁻¹¹/t.
  - At 13 and 14 baths, an independent pointwise-frequency algorithm reproduces the
    Lehmann Green function to 2.3×10⁻¹²/t and 4.1×10⁻¹²/t.
- **Cost.** One 12-bath solve costs about one cent of cloud GPU time. One 14-bath
  solve costs about $0.60.

[BENCHMARK.md](BENCHMARK.md) gives the method, per-phase timings, cold starts,
memory, accuracy, cost and how to reproduce. A controlled CPU baseline is to be added.

## Why bath size matters

[`examples/bath_convergence.py`](examples/bath_convergence.py) takes one fixed, analytic
d-wave hybridisation and discretises it into 8, 10, 12 and 14 bath orbitals. Each larger
bath is a strictly better quadrature of the same function, at U = 8t.

![Spectra, anomalous Green function and static observables for 8 to 14 bath orbitals](docs/bath_convergence.png)

- **8 baths gets the antinodal spectrum wrong.**
  - The lowest (π,0) excitation is at 0.265 t with 8 baths. It moves to 0.148 t with
    12 baths and stays at 0.139–0.148 t with 14.
  - The 8-bath (π,0) spectral function differs from the 14-bath one by up to 0.34/t;
    the 12-bath one differs by 0.04/t.
- **The d-wave pair amplitude is already close at 8 baths:** 0.0249, against
  0.0250–0.0263 for every larger bath.
- **How the bath is discretised matters as much as how big it is.** Putting a bath level
  exactly at zero energy cuts the pair amplitude by about a factor of eight. This held in
  all four such baths tried, with 10 to 13 orbitals.

This is one synthetic hybridisation, not a self-consistent CDMFT bath, so it is not a
verdict on published 8-bath results. It shows the check that 12–14 baths now make
possible. Details and all numbers are in [docs/bath_convergence.md](docs/bath_convergence.md).

## Hamiltonian

```text
H = Σpq h↑pq c†p↑ cq↑ + Σpq h↓pq c†p↓ cq↓
  + Σpq (Δpq c†p↑ c†q↓ + h.c.)
  + Σi Ui ni↑ ni↓ ,
```

Orbitals `0..3` are the four plaquette sites and orbitals `4..` are bath orbitals.
All one-body matrices are real, and the Hubbard interaction acts on the four cluster
sites. Pairing does not conserve particle number, so the solver works in sectors of
fixed `S = n↑ − n↓` and fixed C2v point-group irrep.

## What is computed

- The ground state in a chosen `(S, R)` sector, with its residual and the next Ritz
  value.
- The Nambu cluster Green function for each of the four plaquette irreps, in Lehmann
  form:

  ```text
  G(z)[I,J] = Σk Q[k,I] Q[k,J] / (z − W[k])
  ```

  The site ordering is `[cluster up, cluster down-hole]`.
- Convergence records for every particle/hole and irrep block.

The Green function comes from block Lanczos, so the matrix residues are exact outer
products. This avoids the causality artifacts of separately truncated scalar
continued fractions. A pointwise frequency-grid resolvent (`fixed_grid`) is available
as an independent method and needs less memory.

## Validation

The test suite (`pytest -q`, needs a CUDA GPU) compares the solver with:
- the exact quadratic Nambu solution at `U = 0`;
- an independent dense Jordan–Wigner implementation that shares no solver code;
- the reference and sparse engines, and every solver mode with its symmetry reduction
  turned off.

Measured agreement:

| Check | Error |
|---|---:|
| `U = 0`, 8 baths, against the exact quadratic solution | 8.5×10⁻¹² (Green-function element) |
| `U = 0`, 14 baths (2.27×10⁹ states), ground energy | 3.6×10⁻¹⁵ t |
| Small interacting case, against the independent dense code | 8.7×10⁻¹⁰ (Matsubara), 7.8×10⁻⁹ (real axis, η = 0.01) |
| 8-bath interacting impurity, against PyQCM | 3.5×10⁻¹¹ relative (Green function) |
| Decoupled 12-bath limit | 2.8×10⁻¹⁴ (energy), 1.7×10⁻¹¹ (Green function) |
| Lehmann solver against the pointwise-grid solver, 13 and 14 baths | 2.3×10⁻¹² /t, 4.1×10⁻¹² /t |

Every solve reports its Lanczos residuals and per-block convergence. Check them, and
check that the convergence frequencies match your use, before relying on a result.

## Installation

Python 3.10 or newer and an NVIDIA GPU are required. CuPy wheels are CUDA-major-version
specific. From a source checkout, install the extra matching your CUDA toolkit/driver stack:

```bash
# CUDA 13.x
pip install '.[cuda13]'

# or CUDA 12.x
pip install '.[cuda12]'

# development/test installation
pip install -e '.[cuda13,test]'
```

If you manage CuPy separately (for example through conda), install this package
without a CUDA extra. The Python dependencies are NumPy and SciPy; CuPy supplies
`cupyx`.

## Quick start

Generate a small synthetic input and solve it:

```bash
python examples/write_synthetic_problem.py /tmp/problem.npz
gpu-ed-solve /tmp/problem.npz /tmp/solution.npz --engine fast
```

Library use:

```python
import numpy as np
from gpu_ed import Solver, lehmann_green, read_problem_npz

imp = read_problem_npz('/tmp/problem.npz')
solver = Solver(imp, engine='fast')
ground = solver.ground_state(S=0, R=0)
L = solver.lehmann(check_freqs=(0.05, 0.2, 1.0, 5.0), tol=1e-10, nmax=600)
G = lehmann_green(L, [1j * w for w in (0.05, 0.2, 1.0, 5.0)])

print(ground['E0'], ground['residual'], L['spin_flip'])
```

For real-axis convergence, pass a grid and broadening:

```python
omega = np.arange(-0.2, 0.2 + 0.0005, 0.0005)
L = solver.lehmann(check_freqs=(0.05, 0.2, 1.0), real_grid=omega,
                   eta=0.001, tol=1e-6, nmax=5000)
```

Large-bath modes are opt-in where they change the algorithm or memory layout:

```python
from gpu_ed import fixed_grid, rotate_bath

# Canonical bath rotation. Add `offset` back to eigenvalues of the rotated problem.
rotated_imp, offset = rotate_bath(imp)
solver = Solver(rotated_imp, engine='fast')
ground = solver.ground_state(0, 0, preconditioned=True)

# Host-stage the specialized two-column recurrence. fraction=0 forces the staged
# column through host memory; omit it to size the device prefix automatically.
L = solver.lehmann((0.05, 0.2, 1.0), staged_block=True, staged_fraction=0.0)

# Pointwise full-Nambu resolvents on an upper-half-plane frequency mesh, without
# constructing one common pole set.
zs = 1j * np.array([0.05, 0.2, 1.0])
G, grid_info = fixed_grid(imp, zs, packed=True, rotate=True)
```

The command-line solver exposes the same modes with `--preconditioned`,
`--slater-start`, `--bath-rotation`, `--staged-block`, `--staged-fraction` and
`--max-host-gib`; symmetry reductions can be disabled with `--no-spin-flip`,
`--no-axis-exchange`, `--no-parity-chains` and `--no-two-blocks` for validation.
The preconditioned mode computes one ground eigenpair and therefore reports no
second Ritz estimate. Bath rotation only rotates bath doublets whose normal and
anomalous cluster couplings are proportional; other doublets are left unchanged.
Host staging requires CPU memory for two copies of the staged tail and can become
host–GPU transfer bound.

The command-line solver writes `solution.npz` containing `E0`, `E1`, `residual`,
`iterations`, `converged`, JSON-encoded `info`, `timing`, `axis_exchange` and
`spin_flip` records, and per-irrep arrays `W0..W3` and `q0..q3`. If bath rotation
was requested, reported energies include the rotation constant.

### NPZ input format

Required arrays:

| key | shape | meaning |
|---|---|---|
| `ns` | scalar | number of cluster sites; must be 4 for this solver |
| `nb` | scalar | number of bath orbitals |
| `sites` | `(4, 3)` integer | cluster-site coordinates defining the square plaquette |
| `T` | `(2(ns+nb), 2(ns+nb))` real | Nambu one-body matrix in the order `[cluster up, cluster down-hole, bath up, bath down-hole]` |
| `inter` | `(4, 3)` real | rows `(i, i+ns+nb, Ui)` for the on-site cluster interactions |
| `bath_labels` | `(nb,)` integer, optional | explicit C2v labels of bath orbitals, needed when a decoupled bath orbital's label cannot be inferred |

`gpu_ed.write_problem_npz` constructs this format from an `Impurity` object.
`gpu_ed.read_pyqcm` can parse the mixing=1 text format written by PyQCM, without
importing PyQCM.

## Engines

- `fast`: production path; table-driven matrix-free CUDA kernels, fused ground
  state and block-Lanczos passes. Use this for large problems.
- `free`: reference matrix-free CUDA implementation with a direct term loop.
- `sparse`: explicit sparse Hamiltonian reference path. It is useful only for
  small validation problems; do not use it at production bath sizes.

## Background

ED impurity solvers go back to Caffarel and Krauth (1994). ED studies of d-wave
superconductivity on the CDMFT plaquette include Kancharla et al. (2008), Civelli et al.
(2008–2009) and Foley et al. (2019), all with 8 bath orbitals. Larger baths have been
reached with truncated methods: configuration interaction, natural orbitals, NORG and DMRG.
`gpu-ed` keeps the full Hilbert-space sector, so its results are exact for the given bath
and can serve as a reference for those methods. [docs/references.md](docs/references.md)
has the full list with DOIs, and compares gpu-ed with open codes (EDIpack, PyQCM, HΦ,
Quanty, TRIQS).

## Citing

If you use `gpu-ed`, please cite it using [CITATION.cff](CITATION.cff).

## License

Apache-2.0. See [LICENSE](LICENSE).
