# CLAUDE.md

## Repository purpose

Standalone open-source GPU exact-diagonalisation impurity solver. It contains one numerical solver component migrated out of a larger research repository and must remain free of project-specific experiments, data, literature notes, and workflow code.

## Migration provenance

The source repository was last viewed at commit:

`a89d01dd3bd7078cc800dbfeadcbd0ac1d24cd28`

The initial standalone migration viewed `f4dec8f0886b660466887c82be1dba7b1cdf6b2f` and mapped:

- `solvers/gpu-ed/ged/*.py` → `src/gpu_ed/{basis,fast,hamiltonian,impurity,kernels,solver}.py`
- `solvers/gpu-ed/bridge/gpu_solve.py` → adapted into `src/gpu_ed/cli.py`
- `solvers/gpu-ed/checks/dense_reference.py` → adapted into `tests/dense_reference.py`

The large-bath solver migration viewed the source repository at the commit above and mapped clean solver code only. It updated `fast.py`, `impurity.py` and `solver.py`; added `block2.py`, `exchange.py`, `grid.py`, `parity.py`, `preconditioned.py` and `slater.py`; and adapted generic bath-rotation and host-staging machinery into `rotation.py` and `paged.py`. Problem-specific inputs, benchmark scripts, measurements archives and workflow code were not copied.

Later changes in the source repository are not automatically included. For a future migration, inspect the new source commit explicitly, diff the same source files, and reapply only solver-relevant algorithmic changes. Preserve this repository's packaging, standalone documentation, and removal of internal process references.

## Structure

- `src/gpu_ed/`: numerical solver package. `solver.py` contains Lanczos and Lehmann logic; `fast.py` and `kernels.py` contain CUDA/CuPy matrix-free engines; `block2.py` and `paged.py` contain device-resident and host-staged two-column recurrences; `parity.py` and `exchange.py` contain exact symmetry reductions; `preconditioned.py` and `slater.py` contain large-bath ground-state methods; `grid.py` contains the pointwise resolvent; `rotation.py` contains canonical bath rotations; `basis.py` contains C2v/sector indexing; `impurity.py` contains the input model; `io.py` and `cli.py` provide NPZ and command-line interfaces.
- `tests/`: standalone validation against exact quadratic limits and an independent dense Jordan–Wigner reference.
- `examples/`: synthetic, non-physical input generation for smoke tests and demonstrations; `prescribed_plaquette.py` is the analytic fixed-bath benchmark Hamiltonian (8/12/13/14 baths).
- `benchmarks/`: `bench.py` (timed full solve + cross-device outputs), `report.py` (tables), `tasks/` (Modal fan-out files) and dated `results/` (JSON records only).
- `tools/modal/`: optional Modal cloud-GPU runner (`mrun`), adapted from the source repository's generic `modal_template`; jobs `gpu-ed`, `bench`, `pytest`, `convergence`. Not a package dependency.
- `docs/`: bath-size convergence write-up and figure (`examples/bath_convergence.py`), and the background/references list.
- `README.md`: user-facing scope, usage, measured performance, validation summary, and limitations.
- `pyproject.toml`: packaging and optional CUDA-specific CuPy dependencies.

## Content boundary

Do not add the source repository's experiment inputs, fitted baths, benchmark or competition material, literature catalogue, review logs, CDMFT drivers, or GPL PyQCM bridge/adapter code. PyQCM interoperability here is limited to clean format parsing; there is no PyQCM dependency.
