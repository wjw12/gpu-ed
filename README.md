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

Balanced bath sets with `nb` divisible by 4 are the simplest production case, but
unbalanced bath counts are supported when each bath orbital's C2v label can be
inferred or is explicitly supplied. End-to-end large-bath validations include 8,
12 and 13 bath orbitals. The fast path is double precision throughout.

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
2. **Monolithic exact 12/13-bath superconducting plaquette solves.** Coupled
   4-cluster + 12/13-bath problems have about 6.01×10⁸/2.33×10⁹ states in the
   full `Sz = 0` sector and 150,279,750/583,420,860 states in the C2v `R0`
   sector. The solver handles those sectors and all particle/hole Krylov sectors
   on one consumer GPU, using host-staged columns when device memory requires it.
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
5. **Reduced-storage two-column recurrences.** A specialized real two-column
   block recurrence retains fewer FP64 Krylov vectors than the conventional
   block path and falls back to the rank-revealing implementation when its
   measured orthogonality is insufficient.
6. **Exact spatial-symmetry reductions.** When the Hamiltonian and projected
   state pass explicit x/y-exchange and reflection-parity checks, equivalent
   irreps are derived rather than recomputed and opposite-parity Nambu channels
   can share one Hamiltonian application.
7. **Large-bath solver modes.** The fast engine includes a locally optimal
   preconditioned ground-state solver, a deterministic Slater-determinant start,
   canonical bath Bogoliubov rotations, a pointwise frequency-grid resolvent,
   and an optional host-staged block recurrence for columns that do not fit in
   device memory.
8. **Permissive licensing and no copied solver code.** The implementation was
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

The 182.6 s twelve-bath entry above is the historical application measurement after
the first fused-kernel and spin-flip improvements; before those improvements the
same problem took 379.8 s. A later fixed-bath end-to-end spectrum study measured
the larger-bath performance work separately on the same RTX 4060 Ti:

| Coupled bath orbitals | C2v `R0, Sz=0` dimension | Before | After | Speedup | Numerical check |
|---|---:|---:|---:|---:|---|
| 12 | 150,279,750 | 149.23 s | 51.94 s | 2.87× | Registered energy, Matsubara, real-axis and spectral-bin checks passed; this exceeds the study's registered 3× target time by 2.20 s |
| 13 | 583,420,860 | 27 min 37 s | 12 min 10 s | 2.27× | Full matrix agreed with an independent pointwise frequency-grid calculation to 2.01×10⁻¹²/t; both antinodal peak bins stayed at −0.60t |

The optimized path combines the preconditioned ground solver, canonical bath
rotation, reduced-storage two-column recurrence, packed opposite-parity chains,
exact axis exchange, fused FP64 reductions and, when needed, host-staged columns.
H100 performance has not been measured; do not extrapolate these consumer-GPU
measurements as a hardware benchmark.

Memory scaling is the hard limit. The C2v-reduced sector dimensions are about
1.50×10⁸ states at 12 baths, 5.83×10⁸ at 13 baths, 2.27×10⁹ at 14 baths and
3.45×10¹⁰ at 16 baths. One FP64 vector therefore costs roughly 1.1, 4.3, 16.9
and 257 GiB respectively, before the several vectors required by ground-state
Lanczos or block Lehmann recurrences. Host staging can move selected block-Lanczos
columns through CPU memory, but it does not remove the minimum device-resident
Hamiltonian-application workspace. Exact monolithic ED at 16 baths is outside
this package's single-GPU design.

## Correctness checks included here

The test suite is intentionally independent of application data:

- `U = 0` compared with the exact quadratic Nambu solution;
- small interacting problems compared with an independent dense Jordan–Wigner
  implementation that shares no solver code;
- the sparse, reference matrix-free, and fast table-driven engines;
- the guarded spin-flip and axis-exchange Lehmann paths compared with explicitly
  computing every particle/hole and irrep block;
- packed opposite-parity chains, the pointwise frequency-grid solver, the
  preconditioned ground solver, canonical bath rotation, and forced host staging;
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
