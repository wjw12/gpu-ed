"""One gpu-ed-solve run: problem.npz (uploaded with --input) -> solution.npz on the Volume.

    tools/modal/mrun launch gpu-ed --gpu H100! --input problem.npz
    tools/modal/mrun launch gpu-ed --gpu A100-80GB --input p.npz \
        --args "{INPUTS}/p.npz {RUN_DIR}/solution.npz --preconditioned --bath-rotation"

A solve writes solution.npz only at the end, so a preempted attempt reruns from the start.
"""
from spec import Job, cupy_cuda13_image

JOB = Job(
    name='gpu-ed',
    image=cupy_cuda13_image,
    include=['src/gpu_ed'],
    pythonpath=['src'],
    command=['{PYTHON}', '-m', 'gpu_ed.cli'],
    default_args=['{INPUTS}/problem.npz', '{RUN_DIR}/solution.npz'],
    gpu='A100-80GB', cpu=4, memory_mib=65536,
    attempt_timeout_s=2 * 3600, budget_hours=3,
    notes='gpu-ed-solve: problem.npz -> solution.npz',
)
