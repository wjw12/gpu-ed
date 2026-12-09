"""Timing benchmark of the prescribed paired plaquette (benchmarks/bench.py).

Fan out with a tasks file (benchmarks/modal_tasks.py writes them); each task is one fresh
process in its own container, writing <tag>.json and <tag>.npz into its folder.
    tools/modal/mrun launch bench --gpu H100! --tasks tasks-h100.json
Retries are limited to one so a timing never silently comes from a preempted rerun; the
attempt number is recorded in every result.
"""
from spec import Job, cupy_cuda13_image

JOB = Job(
    name='bench',
    image=cupy_cuda13_image,
    include=['src/gpu_ed', 'examples', 'benchmarks/bench.py'],
    pythonpath=['src'],
    command=['{PYTHON}', 'benchmarks/bench.py', '{RUN_DIR}'],
    default_args=['--baths', '8', '--mode', 'optimized', '--repeat', '2'],
    env={'OMP_NUM_THREADS': '1', 'OPENBLAS_NUM_THREADS': '1'},
    gpu='L4', cpu=4, memory_mib=65536,
    attempt_timeout_s=2 * 3600, budget_hours=2, retries=1,
    commit_every_s=600,            # keep Volume commits out of the timed region
    notes='timing benchmark (prescribed plaquette, 8/12/13 baths)',
)
