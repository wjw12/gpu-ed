# Benchmarks

Measured speed and accuracy of `gpu-ed` on data-centre GPUs (L4, A100, H100, and B200 for 14 baths), rented from
[Modal](https://modal.com) on 9 December 2026 (UTC). Every number below comes from the JSON
records in [`benchmarks/results/2026-12-09-modal/`](benchmarks/results/2026-12-09-modal/).
They were produced by [`benchmarks/bench.py`](benchmarks/bench.py) and summarised by
[`benchmarks/report.py`](benchmarks/report.py).

## Test problem

[`examples/prescribed_plaquette.py`](examples/prescribed_plaquette.py) defines a synthetic,
fixed-bath, paired one-band plaquette:
- U/t = 8, μ/t = 2, nearest-neighbour hopping t = 1, diagonal hopping t′ = −0.3;
- one bath orbital per C2v irrep per Gauss–Legendre energy node on [−√3, √3] t;
- a d-wave-like pairing source in the bath couplings.

It is a test Hamiltonian, not a fitted or self-consistent bath. All solves target the
ground state in sector R0, Sz = 0.

| Baths | Construction | Sector dimension | Ground energy E0 / t |
|---:|---|---:|---:|
| 8 | 2 nodes per irrep | 676,732 | −18.819896102930 |
| 12 | 3 nodes per irrep | 150,279,750 | −23.149758409590 |
| 13 | 12 + one A1 level at +0.41 t coupled 0.23 t to every site | 583,420,860 | −23.280362005783 |
| 14 | 12 + one level at +0.41 t in each of the two antinodal irreps (`antinodal=True`) | 2,268,821,720 | −23.392707198889 |

Use these energies to check a new installation (`benchmarks/report.py` contains the full-precision values).

## Method

- **What is timed.** One full solve: impurity setup, Hamiltonian tables, the ground
  state and every Lehmann block of the 8×8 Nambu cluster Green function.
  - Lehmann blocks are converged to a successive-iteration tolerance of 10⁻¹² at
    Matsubara frequencies ω = 0.05, 0.2, 1, 5 and at 101 real frequencies on
    [−1, 0] t with η = 0.05 t.
  - Problem generation and file I/O are outside the timer.
- **Modes.**
  - *Default:* the fast engine with fused Lanczos for the ground state.
  - *Optimized:* adds `--bath-rotation --preconditioned`. The canonical bath rotation
    is an exact basis change that removes most bath pairing terms. The preconditioned
    solver is a different exact eigensolver that needs fewer iterations.
  - Both modes use the same Lehmann stage and tolerances. The optimized mode returns
    no second Ritz estimate `E1`.
- **Processes.** Each 12-bath configuration ran in three separate containers. Each
  container solved twice:
  - *cold*: the first solve, including about 8–12 s of CUDA kernel compilation (NVRTC);
  - *warm*: the second solve, what a long-running calculation sees.

  The 13-bath and 8-bath problems ran in one container each.
- **Retries.** Retried attempts would have been excluded. None occurred: every task
  finished on its first attempt.
- **Recording.** `nvidia-smi` clocks, power, utilisation and memory were sampled every
  second during each solve. The CPU thread count was one (`OMP_NUM_THREADS=1`).
- **Software.** CuPy 14.2.0 on CUDA 13 wheels, NumPy 2.5.4, SciPy 1.18.1, Python 3.12,
  NVIDIA driver 620.70.06. Solver source SHA-256 `deab959d…` matches commit `72e602d`
  (recorded in every result).
- **Hardware.** L4 24 GB; A100 80GB, where the request landed on both PCIe and SXM4
  cards (timings within 2%, pooled below); H100 80GB HBM3 (SXM), requested as `H100!`
  so it could not be substituted.

## Speed

### Twelve baths, warm full solve

Median of three processes, with range.

| GPU | Mode | Full solve (s) | Ground state (s) | Lehmann (s) | Ground iterations | Lehmann steps |
|---|---|---:|---:|---:|---:|---:|
| L4 | default | 100.7 (94.7–101.3) | 36.6 | 64.0 | 165 | 470 |
| L4 | optimized | 61.5 (61.2–63.7) | 11.3 | 50.1 | 66 | 460 |
| A100 80GB | default | 31.8 (31.5–31.9) | 10.8 | 21.0 | 165 | 470 |
| A100 80GB | optimized | 19.7 (19.6–20.0) | 2.8 | 16.9 | 66 | 470 |
| H100 80GB | default | 13.3 (13.3–13.3) | 4.4 | 8.9 | 165 | 470 |
| H100 80GB | optimized | 8.4 (8.4–8.7) | 1.3 | 7.0 | 66 | 470 |

Setup takes under 0.2 s in every case.

- **Where the optimized mode helps.** It speeds up the ground state 3.2–3.9×; the
  Lehmann stage changes only through the rotated basis. End to end it gives
  1.6× on every card.
- **Lehmann step counts.** The stopping test runs every 10 steps, so the count can
  differ by one test interval between cards. The L4's 460 against 470 is that effect;
  the results agree to round-off (see Accuracy).

### Cold start

| GPU | 12 baths default (s) | 12 baths optimized (s) | 8 baths optimized, cold → warm (s) |
|---|---:|---:|---:|
| L4 | 113.2 | 77.1 | 12.7 → 0.47 |
| A100 80GB | 43.5 | 30.6 | 8.5 → 0.25 |
| H100 80GB | 22.0 | 16.8 | 9.5 → 0.33 |

Kernel compilation costs about 8–12 s per process and dominates small problems. Solve
many impurities in one process (for example, a DMFT loop) to pay it once. CuPy also
caches compiled kernels on disk between processes on the same machine.

### Thirteen baths

One cold process per GPU.

| GPU | Method | Full solve (s) | Ground (s) | Lehmann (s) | Ground iterations | Lehmann steps | GPU memory used |
|---|---|---:|---:|---:|---:|---:|---:|
| A100 80GB (SXM4) | default Lehmann | 158.8 | 40.4 | 118.2 | 140 | 610 | 38.8 GB |
| H100 80GB | default Lehmann | 70.0 | 18.1 | 51.7 | 140 | 620 | 38.9 GB |
| H100 80GB | pointwise grid (`fixed_grid`) | 100.8 | – | – | – | – | 13.9 GB |

The pointwise grid solver returns G only at the requested 105 frequencies. It is an
independent algorithm, used here as a cross-check, and it needs about a third of the
memory. The Lehmann path holds a 37.5 GiB CuPy pool, so 13 baths does not fit on a
24 GB L4 without the host-staged recurrence (`--staged-block`), which was not timed in
this set.

### Fourteen baths

The 14-bath sector has 2,268,821,720 states (16.9 GiB per FP64 vector). That is above
2³¹, so it also tests the kernels' 64-bit indexing. These runs were done separately,
one cold process per task.

| GPU | Method | Full solve (s) | Ground (s) | Lehmann (s) | Ground iterations | Lehmann steps | CuPy pool held | Peak GPU memory used |
|---|---|---:|---:|---:|---:|---:|---:|---:|
| B200 (180 GB) | default Lehmann | 334.8 | 64.9 | 269.5 | 150 | 770 | 98.0 GiB | 101.0 GB |
| H100 80GB | pointwise grid (`fixed_grid`) | 614.5 | – | – | 150 | – | 49.1 GiB | 52.6 GB |
| H100 80GB | ground state only, U = 0 | 69.9 | – | – | 135 | – | 50.8 GiB | – |

- **Lehmann on an 80 GB card.** The Lehmann path's 98 GiB pool does not fit on an
  80 GB H100 or A100, so it ran on the B200. The grid solver needs about half the
  memory and fits on the H100.
- **The U = 0 check.** The ground state at U = 0 matched the exact quadratic energy
  to 3.6×10⁻¹⁵ t (E0 = −30.947425868309 t, residual 3.7×10⁻¹¹).
- **Hamiltonian application.** One application of H took 166 ms on the B200 and
  191 ms on the H100. The vectors move at about 219 GB/s, a lower bound; the real
  traffic through the gather kernel is higher.

### Hamiltonian application

Median of 10 single-column FP64 applications on the R0, Sz = 0 sector, after 2 warm-up
calls:

| GPU | 8 baths | 12 baths | 13 baths |
|---|---:|---:|---:|
| L4 | 0.18 ms | 93.9 ms | – |
| A100 80GB | 0.09 ms | 26.6 ms | 108.2 ms |
| H100 80GB | 0.08 ms | 10.1 ms | 42.8 ms |

At 12 baths the H100 is 2.6× faster per application than the A100 and 9.3× faster
than the L4.
- **H100 against A100.** This is more than the nominal memory-bandwidth ratio of about
  1.7. The gather kernel's irregular access is sensitive to cache size and memory
  latency as well as bandwidth.
- **8 baths.** The 5 MB vector fits in cache, so these times measure launch latency,
  not throughput.

### Clocks and power during the 12-bath solves

| GPU | Median SM clock (max) | Median power (limit) | GPU utilisation |
|---|---:|---:|---:|
| L4 | 0.89–1.0 GHz (2.04) | 72 W (72 W) | 99% |
| A100 80GB | 1.41 GHz (1.41) | 250–300 W (500 W) | 99% |
| H100 80GB | 1.98 GHz (1.98) | 537–568 W (700 W) | 97% |

The L4 runs at its power cap with the SM clock at about half its maximum. This is why
it is slower than the 16 GB consumer RTX 4060 Ti used in development, although the two
cards have similar memory bandwidth.

### Against the development RTX 4060 Ti

In the development study, the same 12-bath problem took 73.9 s (current default
algorithm) and 51.9 s (optimized) on an RTX 4060 Ti. Those were single fresh-process
measurements with a 13 GiB pool cap and a small extra lattice reconstruction inside
the timer, so they compare most closely with the cold column above:
- H100: 22.0 s and 16.8 s, about 3× faster;
- A100: 43.5 s and 30.6 s, about 1.7× faster;
- L4: 113.2 s and 77.1 s, about 1.5× slower.

The 13-bath development figure (12 min 10 s) used a host-staged driver that is not
the packaged path and is not comparable.

## Accuracy

All 48 solves in the main set (3 problems × modes × repeats × GPUs) and both interacting 14-bath solves converged with every Lehmann
block marked converged.

| Baths | Solves | Spread of E0 across GPUs, modes and repeats | Max distance of E0 from reference | Max Green-function difference | Max ground residual | Max zeroth-moment error |
|---:|---:|---:|---:|---:|---:|---:|
| 8 | 9 | 3.6×10⁻¹⁵ t | 7.1×10⁻¹⁵ t | 5.7×10⁻¹³ /t | 7.3×10⁻¹¹ | 1.1×10⁻¹⁵ |
| 12 | 36 | 1.4×10⁻¹⁴ t | 1.1×10⁻¹⁴ t | 1.9×10⁻¹¹ /t | 9.0×10⁻¹¹ | 1.0×10⁻¹⁵ |
| 13 | 3 | 1.1×10⁻¹⁴ t | 9.6×10⁻¹⁴ t * | 2.3×10⁻¹² /t | 6.9×10⁻¹¹ | 1.7×10⁻¹⁵ |
| 14 | 2 | 0 (same E0 to the last bit) | – | 4.1×10⁻¹² /t | 5.3×10⁻¹¹ | 3.9×10⁻¹⁵ |

\* The 13-bath reference is given to 12 decimal places.

- **Green-function difference.** This is the largest absolute element difference of the
  full 8×8 Nambu matrix over all 105 frequencies, measured against the first run of the
  same problem. The largest element is about 0.30/t, so 1.9×10⁻¹¹/t is about
  6×10⁻¹¹ relative.
- **Zeroth-moment error.** max |QᵀQ − I|, the anticommutator sum rule of the Lehmann
  weights.
- **Default against optimized.** At 12 baths the two modes agree to 1.4×10⁻¹⁴ t in
  energy and 1.9×10⁻¹¹/t in G. The optimized ground residual (9.0×10⁻¹¹) is larger
  than the default one (2.7×10⁻¹¹), but both are below the 10⁻¹⁰ stopping threshold.
- **Different algorithms.** At 13 baths, the pointwise grid solver and the Lehmann
  solver agree to 2.3×10⁻¹²/t at all 105 frequencies. At 14 baths the B200 Lehmann
  and H100 grid solves agree to 4.1×10⁻¹²/t (7.0×10⁻¹⁴/t on the Matsubara points).
- **Determinism.** The second solve in each process reproduced the first bit for bit.
  Different GPU types agree to round-off, not bitwise.
- **Test suite.** `pytest` passed on the L4 (14 tests). It was not rerun on the A100 or H100.

## Cost

Modal on-demand GPU list prices at the time: L4 $0.80/h, A100 80GB $2.50/h,
H100 $3.95/h. These cover the GPU only; CPU and RAM are billed separately and are small.

| Solve | L4 | A100 80GB | H100 80GB |
|---|---:|---:|---:|
| 12 baths, warm, optimized | $0.014 | $0.014 | $0.009 |
| 12 baths, warm, default | $0.022 | $0.022 | $0.015 |
| 13 baths, cold, default | – | $0.110 | $0.077 |

At 14 baths the B200 Lehmann solve cost about $0.58 (B200 at $6.25/h). The H100 grid solve cost about $0.67.

For this problem the H100 is both the fastest and the cheapest card per solve. The
complete benchmark set used 34 GPU-minutes, about $1.10 of GPU time.

## Not covered

- No CPU baseline yet. A controlled CPU comparison is to be added.
- One problem family; times depend on the bath couplings, convergence settings and
  requested frequencies.
- No 13-bath run on the L4 (host-staged path), and no H200 or multi-GPU runs. The B200
  ran only the 14-bath Lehmann solve, once.
- 15 baths (8.84×10⁹ states, about 66 GiB per vector) was not attempted; it does not
  fit the Lehmann path on any single current GPU.
- Single-solve timings. Throughput when many independent impurities share one GPU was
  not measured.

## Reproduce

On a local CUDA GPU:

```bash
pip install -e '.[cuda13]'
python benchmarks/bench.py out --baths 12 --mode optimized --repeat 2 --matvec
python benchmarks/report.py out-parent-dir     # folders of <tag>.json/<tag>.npz
```

On Modal (`tools/modal/README.md` covers setup):

```bash
tools/modal/mrun launch bench --gpu 'H100!' --tasks benchmarks/tasks/h100.json
tools/modal/mrun get RUN_ID --wait
python benchmarks/report.py .compute/modal/RUN_ID
```
