# gpu-ed

`gpu-ed` is a GPU exact-diagonalisation (ED) impurity solver for zero-temperature,
real singlet-Nambu problems on a 2×2 plaquette. It computes the interacting ground
state and the matrix-valued Nambu cluster Green function in Lehmann form without
storing the impurity Hamiltonian matrix.

The intended use is as the impurity solver inside cluster dynamical mean-field
theory (CDMFT) or a related embedding calculation. This repository deliberately
contains only the impurity solver: no lattice self-consistency driver, bath-fit
driver, periodization code, application data, or experiment-specific workflow.

## Problem class

The site-basis Hamiltonian is

```text
H = Σpq h↑pq c†p↑ cq↑ + Σpq h↓pq c†p↓ cq↓
  + Σpq (Δpq c†p↑ c†q↓ + h.c.)
  + Σi Ui ni↑ ni↓ ,
```

where orbitals `0..3` are the four cluster sites, orbitals `4..` are bath
orbitals, all one-body matrices are real, and the interaction is the on-site
Hubbard interaction on the four cluster sites.

The implementation exploits the plaquette's C2v point group. After rotation of
the four cluster sites to C2v molecular orbitals, every orbital carries a label
in `Z2 × Z2`; a Fock state transforms as the XOR of its occupied labels. The
solver uses sectors labelled by

```text
S = nup - ndn,
R = point-group irrep XOR label.
```

Pairing conserves `S` but not particle number, so the solver keeps tensor-product
blocks labelled by occupation number and irrep and applies pairing hops between
neighboring blocks matrix-free.

The production target is `nb` divisible by 4 (an equal number of bath orbitals per
C2v irrep), validated at 8 and 12 bath orbitals. Smaller unbalanced examples are
used in the tests. The fast path is double precision throughout.

## What is computed

- the lowest state in a selected `(S, R)` sector by Lanczos;
- the 2×2 Nambu cluster Green function for each of the four plaquette irreps;
- a Lehmann representation

```text
G(z)[I,J] = Σk Q[k,I] Q[k,J] / (z - W[k])
```

in the site ordering `[cluster up, cluster down-hole]`;
- convergence metadata for every particle/hole and irrep block.

The Green function is constructed with a two-vector block band Lanczos method.
Residues are represented as outer products rather than as independently truncated
scalar continued fractions. For a converged calculation this keeps the matrix
residue structure explicit and avoids the sign/causality artifacts that can appear
in separately truncated scalar continued fractions.

## Main implementation contribution

This package combines several techniques that, to the authors' knowledge, have not
previously been available together in an open ED impurity solver for this problem
class:

1. **Matrix-free Nambu × point-group factorization on GPU.** The Hamiltonian is
   applied from precomputed hop tables in CUDA/CuPy kernels. No sparse or dense
   Hamiltonian matrix of the large Nambu sector is stored.
2. **Monolithic exact 12-bath superconducting plaquette solves.** A coupled
   4-cluster + 12-bath problem has about 6.01×10⁸ states in the full `Sz = 0`
   sector and 150,279,750 states in its C2v `R0` sector. The solver handles that
   sector and all particle/hole Krylov sectors on one consumer GPU.
3. **Guarded spin-flip reduction.** When `h↑ = h↓`, `Δ = Δᵀ`, the two-body term
   has the required symmetry, and the measured ground-state asymmetry is small,
   the hole Lehmann Krylov spaces are exact spin-flip images of the particle
   spaces. The hole half is then derived analytically rather than recomputed.
   The guard is explicit: if the Hamiltonian or state fails the test, both parts
   are computed.
4. **Fused block-Lanczos GPU passes.** Matrix-vector products can directly form
   `XᵀHX`, Lanczos updates can form their own Gram matrices, and redundant
   Cholesky-QR passes are skipped only when the measured Gram matrix is already
   orthogonal at rounding level.
5. **Permissive licensing and no copied solver code.** The implementation was
   written from the Hamiltonian and published algorithmic ideas. It does not copy
   PyQCM or EDIpack source code and is released under Apache-2.0. A parser for
   PyQCM's text impurity format is included for interoperability, but PyQCM is
   not a dependency.

The contribution is numerical and algorithmic. It is not a new physical
Hamiltonian, not a new DMFT approximation, and not a proof that bath truncation
or a particular physical model is correct.

## Measured performance

Measurements below are from the original development runs on one NVIDIA GeForce
RTX 4060 Ti 16 GB (CuPy 14.2.0, CUDA 13, Python 3.12). That card measured
231 GB/s streaming bandwidth and 286 double-precision GFLOPS in the development
microbenchmarks. Times depend on the sparsity/term count of the impurity matrix,
requested Green-function convergence, GPU clocks, and memory pressure; they are
measurements, not guaranteed scaling laws.

| Impurity problem | C2v `R0, Sz=0` dimension | GPU result | CPU comparison measured in the same study |
|---|---:|---:|---|
| 4 cluster + 8 bath orbitals | 676,732 | 3.8 s total: 0.8 s ground state + 2.6 s Lehmann form | PyQCM 2.31.1 CPU reference: 48.1 s + 303.0 s on 4 threads (about 90× slower in total) |
| 4 cluster + 12 bath orbitals | 150,279,750 | 182.6 s total: 67.6 s ground state + 114.6 s Lehmann form; 10.8 GiB GPU memory held | PyQCM on-the-fly CPU run did not finish the ground state within its 6 h stop; it used one thread and 4.8 GB RAM when stopped |

The CPU/GPU comparison is for the same impurity problem and comparable Green-function
use in the development study, not a controlled benchmark of every implementation or
output representation. It should be read as application-level context rather than a
universal performance ratio.

The 12-bath time is after the fused-kernel and spin-flip improvements. Before
those improvements the same problem took 379.8 s (119.6 s ground state, 259.7 s
Lehmann form). The spin-flip reduction halves the number of hole Krylov runs when
its guard accepts; in the measured run the Lehmann step count fell from 1060 to
530 band steps.

Memory scaling is the hard limit. At 16 bath orbitals the C2v-reduced ground
sector is about 3.45×10¹⁰ states, or roughly 257 GiB for one double-precision
vector before Krylov and block-Lanczos workspace. Exact monolithic ED at that
size is outside this package's single-GPU design.

## Correctness checks included here

The test suite is intentionally independent of application data:

- `U = 0` compared with the exact quadratic Nambu solution;
- a small interacting problem compared with an independent dense Jordan–Wigner
  implementation that shares no solver code;
- the sparse, reference matrix-free, and fast table-driven engines;
- the guarded spin-flip Lehmann path compared with explicitly computing both
  particle and hole Krylov spaces;
- NPZ round-trip and command-line execution.

Run them with:

```bash
pytest -q
```

A CUDA device is required; the GPU tests are skipped if CuPy cannot see one.

### Development validation measurements

In the original validation runs, the Lehmann solver reported:

| Check | Measured error |
|---|---:|
| `U = 0`, exact quadratic reference, 8 bath | max Green-function element error 8.51×10⁻¹² |
| small interacting case vs independent dense code | 8.73×10⁻¹⁰ on Matsubara points; 7.77×10⁻⁹ on an 801-point real-axis grid at η = 0.01 |
| 8-bath reference impurity vs PyQCM | relative Green-function difference 3.45×10⁻¹¹ with the fast engine |
| decoupled 12-bath limit | energy error 2.84×10⁻¹⁴; Green-function error 1.73×10⁻¹¹ |
| fast vs reference matrix-free kernels | matrix-vector agreement at the 10⁻¹⁵ relative level; fused and unfused kernels bit-identical in the development comparisons |
| spin-flip derivation | about 10⁻¹¹–10⁻¹³ relative Green-function agreement in the tested symmetric problems |

These are historical measurements on the development problems. They are not a
substitute for validating convergence on a new impurity problem.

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

The command-line solver writes `solution.npz` containing `E0`, `E1`, `residual`,
`iterations`, `converged`, JSON-encoded `info`, `timing` and `spin_flip` records,
and per-irrep arrays `W0..W3` and `q0..q3`.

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

## Scope and limitations

Not currently supported:

- finite temperature;
- complex one-body matrices, Peierls phases, or magnetic-field terms that make
  the problem complex;
- triplet pairing or spin-flip terms;
- interactions beyond on-site Hubbard repulsion on the four cluster sites;
- cluster shapes other than a real 2×2 C2v plaquette;
- normal-state fixed-`N` impurity solvers as a separate optimized path;
- truncated CI/NORG/DMRG approximations for very large baths;
- DMFT self-consistency, bath fitting, lattice averages, or periodization.

The solver reports Lanczos residuals and per-block convergence metadata. A
returned Lehmann form should not be treated as converged unless those records
are inspected and the choice of check frequencies or real-axis grid matches the
intended use.

## License

Apache-2.0. See [LICENSE](LICENSE).
