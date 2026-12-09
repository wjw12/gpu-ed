# Running gpu-ed on Modal

`mrun` runs a gpu-ed command on a [Modal](https://modal.com) cloud GPU (L4, A100, H100, B200, …). It records every run, keeps results on a Modal Volume, and tolerates preemption. This is optional tooling: the solver package does not depend on it.

Requirements: a Modal account and token (`modal token new`, which writes `~/.modal.toml`, or `MODAL_TOKEN_ID`/`MODAL_TOKEN_SECRET` in a repository `.env`). `mrun` uses `$MODAL_PYTHON`, the `uv tool install modal` interpreter, or `uv run --with modal`.

## Use

```
tools/modal/mrun jobs                                   # job files and placeholders
tools/modal/mrun launch pytest --gpu L4                 # test suite on a cloud GPU
tools/modal/mrun launch gpu-ed --gpu 'H100!' --input problem.npz
tools/modal/mrun launch bench --gpu A100-80GB --tasks benchmarks/tasks/a100.json
tools/modal/mrun status [RUN_ID]                        # latest run by default
tools/modal/mrun logs RUN_ID [--task NAME]              # every task by default
tools/modal/mrun get RUN_ID --wait                      # -> .compute/modal/RUN_ID/
tools/modal/mrun cancel RUN_ID
tools/modal/mrun resume RUN_ID [--gpu B200]             # refuses while a task is still running
tools/modal/mrun local bench --args "--baths 8"         # same contract on this machine
```

- `--gpu` takes a Modal GPU string: `L4`, `A100-80GB`, `H100`, `B200`, `H100:2`, or `"H100,A100-80GB"` (first available). Modal may upgrade an `H100` request to an H200; `'H100!'` pins it. Use a pinned, single type for timing runs.
- `--tasks file.json` fans out over independent solves, `[{"name": ..., "args": [...]}, ...]`, one container and one folder per task.
- Arguments may use placeholders (`mrun jobs` lists them): `{RUN_DIR}` is the task folder, `{INPUTS}` holds the `--input` files.
- Run records go to `.compute/modal/runs/` (ignored by git). Results are on the Volume `gpu-ed-runs` (override with `$GPU_ED_MODAL_VOLUME`) under `/<run_id>/<task>/`.
- The repository's `src/`, `examples/` and other files a job lists are mounted at container start, not baked into the image, so source edits do not rebuild the image. `*.npz` files in mounted folders are skipped: pass problem files with `--input`.

## Jobs

| Job | Runs | Notes |
|---|---|---|
| `gpu-ed` | `gpu-ed-solve` (`python -m gpu_ed.cli`) on an uploaded `problem.npz` | default args `{INPUTS}/problem.npz {RUN_DIR}/solution.npz` |
| `bench` | `benchmarks/bench.py` | one retry at most; the attempt number is recorded in each result |
| `pytest` | the test suite | |

The image is CuPy 14.2 on CUDA 13 wheels with pinned NumPy and SciPy (`spec.py`). It needs an NVIDIA driver that supports CUDA 13.

To add a job, copy `jobs/gpu_ed.py` and set `include`, `pythonpath`, `command` and the resources (`gpu`, `memory_mib`, `budget_hours`). Run `mrun local <job>` before the first launch.

## Preemption

Modal can stop a container at any time and rerun the same input. The runner (`worker.py`, `remote.py`) handles this as follows:
- Each task folder on the Volume persists across attempts. `DONE.json` makes a replayed input a no-op. `run.json` records every attempt, its GPU and its exit.
- The command runs as a child process group. The Volume is committed every `commit_every_s` while it runs.
- On preemption, cancel or budget expiry, the `@modal.exit` hook (30 s grace) sends SIGTERM, waits `grace_s`, kills, records the attempt and commits.
- Exit code 75 means "interrupted, checkpoint saved, rerun me". Any other non-zero exit is final (`FAILED.json` with the log tail) unless `retry_on_failure` is set.
- `budget_hours` caps the wall clock of a task across all of its attempts.

A gpu-ed solve writes its output only at the end, so a preempted solve simply reruns from the start. That is acceptable for solves of minutes to an hour.
