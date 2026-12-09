"""Run the test suite on a cloud GPU: tools/modal/mrun launch pytest --gpu L4"""
from spec import Job, cupy_cuda13_image

JOB = Job(
    name='pytest',
    image=lambda: cupy_cuda13_image(['pytest==8.4.2']),
    include=['src/gpu_ed', 'tests', 'examples', 'pyproject.toml'],
    pythonpath=['src', 'examples'],
    command=['{PYTHON}', '-m', 'pytest', '-q', '-p', 'no:cacheprovider', 'tests'],
    gpu='L4', cpu=4, memory_mib=32768,
    attempt_timeout_s=3600, budget_hours=1, retries=0,
    notes='pytest suite on one GPU',
)
