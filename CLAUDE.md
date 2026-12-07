# CLAUDE.md

## Repository purpose

Standalone open-source GPU exact-diagonalisation impurity solver. It contains one numerical solver component migrated out of a larger research repository and must remain free of project-specific experiments, data, literature notes, and workflow code.

## Migration provenance

The source repository was last viewed at commit:

`f4dec8f0886b660466887c82be1dba7b1cdf6b2f`

Source mapping from `/home/orlando/superconductor` at that commit:

- `solvers/gpu-ed/ged/*.py` → `src/gpu_ed/{basis,fast,hamiltonian,impurity,kernels,solver}.py`
- `solvers/gpu-ed/bridge/gpu_solve.py` → adapted into `src/gpu_ed/cli.py`
- `solvers/gpu-ed/checks/dense_reference.py` → adapted into `tests/dense_reference.py`

Later changes in the source repository are not automatically included. For a future migration, inspect the new source commit explicitly, diff the same source files, and reapply only solver-relevant algorithmic changes. Preserve this repository's packaging, standalone documentation, and removal of internal process references.

## Structure

- `src/gpu_ed/`: numerical solver package. `solver.py` contains Lanczos and Lehmann logic; `fast.py` and `kernels.py` contain CUDA/CuPy matrix-free engines; `basis.py` contains C2v/sector indexing; `impurity.py` contains the input model; `io.py` and `cli.py` provide NPZ and command-line interfaces.
- `tests/`: standalone validation against exact quadratic limits and an independent dense Jordan–Wigner reference.
- `examples/`: synthetic, non-physical input generation for smoke tests and demonstrations.
- `README.md`: user-facing scope, usage, measured performance, validation summary, and limitations.
- `pyproject.toml`: packaging and optional CUDA-specific CuPy dependencies.

## Content boundary

Do not add the source repository's experiment inputs, fitted baths, benchmark or competition material, literature catalogue, review logs, CDMFT drivers, or GPL PyQCM bridge/adapter code. PyQCM interoperability here is limited to clean format parsing; there is no PyQCM dependency.
