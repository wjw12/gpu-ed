# Was 8 bath orbitals enough? A bath-size check on a synthetic plaquette

Exact-diagonalisation studies of the 2×2 plaquette normally use 8 bath orbitals because a CPU
solver cannot go much further. With 12 to 14 bath orbitals within reach, the effect of the
bath size can be measured instead of assumed. This note does that for one synthetic problem.

**Scope.** The hybridization is an analytic test function, fixed once and never made
self-consistent. Nothing here is a statement about a material, about cluster DMFT results in
the literature, or about baths obtained by fitting. It shows what the check looks like and how
large the effect can be.

![Spectra, anomalous Green function and static observables for 8 to 14 bath orbitals](bath_convergence.png)

## Result

Within the family that has two or four bath levels in every irrep:

- **The antinodal spectrum changes visibly between 8 and 12 baths and then stops changing.**
  The lowest (π,0) excitation sits at 0.265 t with 8 baths and at 0.148 t with 12 baths
  (four levels in the (π,0) and (0,π) irreps). With 14 baths it is 0.148 t or 0.139 t, depending
  on which other irrep was refined. The (π,0) spectral function at 8 baths differs from the
  14-bath one by up to 0.34/t (broadening 0.1 t); the 12-bath one differs by 0.04/t.
- **The pair amplitude was already right at 8 baths.** The d-wave bond amplitude is 0.0249 at
  8 baths and between 0.0250 and 0.0263 for all larger baths of this family.
- **Each irrep follows its own bath.** The (0,0) and (π,π) spectra move when their own irrep
  goes from two to four levels and hardly otherwise. The (4,4,4,4) bath that would refine all
  four at once needs 16 orbitals and was not run, so 14 baths is a partial check, not a limit.
- **The density and the impurity energy still drift**: density 0.918 → 0.895 and
  E_imp −10.82 t → −10.98 t between 8 and 14 baths.

Baths with a level exactly at zero energy (three levels in an irrep) give a different answer:
the pair amplitude is 0.003, eight times smaller, and the (π,0) excitation is at 0.37 to 0.42 t.
These baths differ from the even ones below the level spacing (about 1 t here), where a
zero-temperature discretization cannot represent a gapless continuum. Which family is closer
to the continuum limit is not decided by these runs.

## Method

The problem is the paired plaquette of `examples/prescribed_plaquette.py`: U = 8 t, μ = 2 t,
t′ = −0.3 t. In each C2v irrep K the cluster orbital couples to a band of levels uniformly
distributed on [−√3 t, √3 t], with hybridization 0.8√2 t and anomalous hybridization
s_K (0.14 + 0.06 e/t)√2 t, where s_K = 0, +1, −1, 0 for K = (0,0), (0,π), (π,0), (π,π).

An n-point Gauss–Legendre rule turns the band into n bath orbitals. It reproduces the
moments of the hybridization function up to order 2n−1, so more levels represent the same
function more accurately, and different sizes can be compared directly. The irreps may use
different n, as long as (0,π) and (π,0) use the same; this gives 10, 12, 13 and 14 bath
orbitals without breaking the lattice symmetry. `examples/bath_convergence.py` builds the
problems, and `tests/test_bath_convergence.py` checks them on a CPU against the closed-form
continuum hybridization.

Each problem was solved exactly (full C2v sector, no truncation) with the default Lanczos
ground state and block-Lanczos Lehmann form. The Lehmann form was converged to a relative
change of 10⁻⁸ at four Matsubara points and on the real axis from −4 t to 4 t at broadening
0.1 t. All 11 solves converged at the first attempt; ground-state residuals are below 10⁻¹⁰.

## Numbers

Differences in the last two columns are against the 14-bath (4,4,4,2) solve: the largest
difference of the Nambu Green function on Matsubara frequencies (fictitious β = 50/t) and of the
electron spectral function on the real axis (broadening 0.1 t), over all four irreps.
E_imp is E0 minus the energy of the decoupled bath.

| baths | levels per irrep | level at 0 | sector dimension | E0 / t | E_imp / t | density | d-wave amplitude | anomalous Σ(0.05i) / t | first (π,0) pole / t | max ΔG(iω) t | max ΔA(ω) t | converged |
|---:|---|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|---|
| 8 | 2,2,2,2 | no | 676,732 | -18.8198961029 | -10.8199 | 0.9182 | 0.02494 | 1.1214 | 0.265 | 0.209 | 0.540 | yes |
| 10 | 2,2,2,4 | no | 10,032,120 | -20.9943088438 | -10.8335 | 0.9175 | 0.02569 | 1.0501 | 0.248 | 0.191 | 0.452 | yes |
| 10 | 4,2,2,2 | no | 10,032,120 | -21.0271517864 | -10.8664 | 0.9118 | 0.02501 | 1.1861 | 0.268 | 0.198 | 0.319 | yes |
| 12 | 2,4,4,2 | no | 150,281,862 | -23.2569125341 | -10.9353 | 0.9007 | 0.02542 | 0.9387 | 0.148 | 0.081 | 0.460 | yes |
| 12 | 4,2,2,4 | no | 150,281,862 | -23.2032356714 | -10.8817 | 0.9112 | 0.02563 | 1.1144 | 0.252 | 0.182 | 0.280 | yes |
| 14 | 2,4,4,4 | no | 2,268,824,580 | -25.4335707634 | -10.9512 | 0.8997 | 0.02632 | 0.8692 | 0.139 | 0.076 | 0.509 | yes |
| 14 | 4,4,4,2 | no | 2,268,824,580 | -25.4665609257 | -10.9842 | 0.8946 | 0.02543 | 0.9508 | 0.148 | 0.000 | 0.000 | yes |
| 10 | 2,3,3,2 | yes | 10,031,856 | -21.1640178689 | -11.7975 | 0.8650 | 0.00332 | 0.0123 | 0.371 | 0.561 | 0.607 | yes |
| 12 | 3,3,3,3 | yes | 150,279,750 | -23.1497584096 | -12.4166 | 0.8442 | 0.00320 | 0.0065 | 0.403 | 0.623 | 0.536 | yes |
| 13 | 3,3,3,4 | yes | 583,420,860 | -24.4402162658 | -12.2296 | 0.8413 | 0.00329 | 0.0072 | 0.417 | 0.621 | 0.493 | yes |
| 13 | 4,3,3,3 | yes | 583,420,860 | -24.2582347940 | -12.0476 | 0.8610 | 0.00321 | 0.0094 | 0.366 | 0.561 | 0.646 | yes |

Restricted to the (π,0) irrep, the spectral difference against (4,4,4,2) is 0.335/t for
(2,2,2,2), 0.039/t for (2,4,4,2) and 0.039/t for (2,4,4,4).

| baths | levels per irrep | GPU | total time | Krylov steps | GPU memory pool |
|---:|---|---|---:|---:|---:|
| 8 | 2,2,2,2 | H100 | 15 s | 2,180 | < 0.1 GiB |
| 10 | 4,2,2,2 | H100 | 26 s | 2,600 | 0.6 GiB |
| 12 | 2,4,4,2 | H100 | 86 s | 2,740 | 11.7 GiB |
| 13 | 4,3,3,3 | H100 | 272 s | 2,940 | 37.5 GiB |
| 14 | 4,4,4,2 | B200 | 1,070 s | 3,020 | 146 GiB |
| 14 | 2,4,4,4 | B200 | 1,109 s | 3,080 | 114 GiB |

These times are longer than the benchmark times in `BENCHMARK.md` because the real-axis
convergence window is eight times wider, which takes about four times as many Krylov steps.

## Reproduce

```bash
tools/modal/mrun launch convergence --gpu 'H100!' --tasks benchmarks/tasks/convergence-h100.json
tools/modal/mrun launch convergence --gpu B200 --tasks benchmarks/tasks/convergence-b200.json
tools/modal/mrun get RUN_ID --wait                       # each run -> .compute/modal/RUN_ID/
mkdir results && cp .compute/modal/convergence-*/nb*/nb*.json results/
python examples/bath_convergence.py plot results --out docs/bath_convergence.png
python examples/bath_convergence.py table results --json summary.json
```

On a local GPU, `python examples/bath_convergence.py solve OUT --set 12a` runs one size.
The full records of the runs shown, with every Lehmann pole and weight, are in
`benchmarks/results/2026-12-09-bath-convergence/`, together with `summary.json`. To redraw
the figure from them without a GPU:

```bash
python examples/bath_convergence.py plot benchmarks/results/2026-12-09-bath-convergence --out docs/bath_convergence.png
```

## Limits of this check

- One synthetic hybridization, one U and one chemical potential, not self-consistent.
- A fixed Gauss–Legendre grid is not how cluster DMFT baths are chosen; fitted baths place
  their levels differently and may converge faster or slower.
- The largest bath refines three of the four irreps. No extrapolation to the continuum is made.
- Real-axis spectra of a finite bath are sets of poles; curves are shown at broadening 0.1 t.
