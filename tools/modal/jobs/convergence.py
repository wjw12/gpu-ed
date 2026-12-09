"""Bath-size convergence example (examples/bath_convergence.py solve), one discretization per task.

    tools/modal/mrun launch convergence --gpu H100! --tasks benchmarks/tasks/convergence-h100.json
    tools/modal/mrun launch convergence --gpu B200 --tasks benchmarks/tasks/convergence-b200.json

Each task writes <tag>.json (energy, convergence records, Lehmann poles and weights) into its folder.
"""
from spec import Job, cupy_cuda13_image

JOB = Job(
    name='convergence',
    image=cupy_cuda13_image,
    include=['src/gpu_ed', 'examples'],
    pythonpath=['src'],
    command=['{PYTHON}', 'examples/bath_convergence.py', 'solve', '{RUN_DIR}'],
    default_args=['--set', '8'],
    env={'OMP_NUM_THREADS': '1', 'OPENBLAS_NUM_THREADS': '1'},
    gpu='H100', cpu=4, memory_mib=65536,
    attempt_timeout_s=3600, budget_hours=1, retries=1,
    notes='bath-size convergence of one fixed synthetic hybridization (8-14 baths)',
)
