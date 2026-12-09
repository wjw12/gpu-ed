"""Summarise benchmark task folders (from `mrun get` or local runs) into markdown tables.

    python benchmarks/report.py RUN_DIR [RUN_DIR ...] [--json summary.json]

Each RUN_DIR holds one folder per task with <tag>.json and <tag>.npz from bench.py. Timings
are grouped by (GPU, baths, mode); fresh processes give the spread. Cross-device agreement
is measured against the first run of each problem on the first GPU given.
"""
import argparse
import json
from collections import defaultdict
from pathlib import Path

import numpy as np

# Ground energies of the prescribed plaquette (R0, Sz=0), for checking a new installation.
REFERENCE_E0 = {8: -18.819896102929974, 12: -23.14975840958986, 13: -23.280362005783, 14: -23.392707198888523}
# On-demand GPU list prices in USD per hour used for the cost column (GPU only, no CPU/RAM).
PRICE = {'L4': 0.80, 'A100-SXM4-80GB': 2.50, 'A100 80GB PCIe': 2.50, 'H100 80GB HBM3': 3.95, 'B200': 6.25}


def short(name):
    return name.replace('NVIDIA ', '')


def load(dirs):
    rows = []
    for d in dirs:
        for j in sorted(Path(d).glob('*/*.json')):
            if j.name in ('run.json', 'DONE.json', 'FAILED.json', 'request.json'):
                continue
            r = json.loads(j.read_text())
            if 'runs' not in r:
                continue
            r['npz'] = j.with_suffix('.npz')
            rows.append(r)
    return rows


def stat(xs):
    xs = sorted(xs)
    if not xs:
        return '–'
    med = xs[len(xs) // 2] if len(xs) % 2 else 0.5 * (xs[len(xs) // 2 - 1] + xs[len(xs) // 2])
    return f'{med:.2f}' if len(xs) == 1 else f'{med:.2f} ({xs[0]:.2f}–{xs[-1]:.2f})'


def main():
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument('dirs', nargs='+')
    ap.add_argument('--json', type=Path)
    a = ap.parse_args()
    rows = load(a.dirs)
    groups = defaultdict(list)
    for r in rows:
        groups[(short(r['device']['name']), r['baths'], r['mode'])].append(r)

    print('| GPU | baths | mode | processes | cold total (s) | warm total (s) | warm ground (s) | warm Lehmann (s) '
          '| H applications | pool held (GiB) | warm $ / solve |')
    print('|---|---:|---|---:|---:|---:|---:|---:|---:|---:|---:|')
    summary = []
    for (gpu, nb, mode), rs in sorted(groups.items(), key=lambda kv: (kv[0][1], kv[0][2], kv[0][0])):
        bad = [r['tag'] for r in rs if r.get('attempt', 1) != 1]
        rs = [r for r in rs if r.get('attempt', 1) == 1]
        cold = [r['runs'][0]['seconds_total'] for r in rs]
        warm = [x['seconds_total'] for r in rs for x in r['runs'][1:]]
        wg = [x.get('seconds_ground') for r in rs for x in r['runs'][1:] if x.get('seconds_ground') is not None]
        wl = [x.get('seconds_lehmann') for r in rs for x in r['runs'][1:] if x.get('seconds_lehmann') is not None]
        apps = sorted({x.get('hamiltonian_applications') for r in rs for x in r['runs']} - {None})
        pool = max(x['pool_held_bytes'] for r in rs for x in r['runs']) / 2**30
        price = PRICE.get(gpu)
        best = warm or cold
        cost = f'{price * sorted(best)[len(best) // 2] / 3600:.4f}' if price and best else '–'
        print(f'| {gpu} | {nb} | {mode} | {len(rs)} | {stat(cold)} | {stat(warm)} | {stat(wg)} | {stat(wl)} '
              f'| {",".join(map(str, apps)) or "–"} | {pool:.1f} | {cost} |' + (f' excluded retried: {bad}' if bad else ''))
        summary.append(dict(gpu=gpu, baths=nb, mode=mode, processes=len(rs), cold=cold, warm=warm,
                            warm_ground=wg, warm_lehmann=wl, applications=apps, pool_gib=pool))

    print('\n| GPU | baths | sector dimension | median time per H application (ms) |')
    print('|---|---:|---:|---:|')
    for r in sorted((r for r in rows if 'matvec' in r), key=lambda r: (r['baths'], short(r['device']['name']))):
        m = r['matvec']
        print(f'| {short(r["device"]["name"])} | {r["baths"]} | {m["dimension"]:,} | {1e3 * m["median_s"]:.2f} |')

    print('\nAccuracy (every run, every repeat):')
    by_nb = defaultdict(list)
    for r in rows:
        by_nb[r['baths']].append(r)
    acc = {}
    for nb, rs in sorted(by_nb.items()):
        ref = next((r for r in rs if r['mode'] not in ('grid', 'ground') and r['npz'].exists()), None)
        e = [x['E0'] for r in rs if r.get('U', 8.0) == 8.0 for x in r['runs'] if 'E0' in x]  # references are U = 8
        g_diff = 0.0
        if ref is not None:
            g0 = np.load(ref['npz'])
            for r in rs:
                if r['npz'].exists():
                    g = np.load(r['npz'])
                    if 'matsubara' not in g.files:   # ground-only runs carry no G
                        continue
                    g_diff = max(g_diff, float(np.max(abs(g['matsubara'] - g0['matsubara']))),
                                 float(np.max(abs(g['real'] - g0['real']))))
        z = [x['zeroth_moment_error'] for r in rs for x in r['runs'] if 'zeroth_moment_error' in x]
        conv = all(x.get('converged') for r in rs for x in r['runs'])
        res = max((x['residual'] for r in rs for x in r['runs'] if 'residual' in x), default=float('nan'))
        acc[nb] = dict(runs=sum(len(r['runs']) for r in rs), energy_spread=max(e) - min(e) if e else None,
                       energy_vs_reference=max(abs(x - REFERENCE_E0[nb]) for x in e) if e and nb in REFERENCE_E0 else None,
                       max_green_difference=g_diff, max_zeroth_moment_error=max(z, default=None),
                       max_residual=res, all_converged=conv,
                       devices=sorted({short(r['device']['name']) for r in rs}),
                       modes=sorted({r['mode'] for r in rs}))
        print(f'- {nb} baths: {acc[nb]}')
    if a.json:
        a.json.write_text(json.dumps(dict(timing=summary, accuracy=acc), indent=2) + '\n')


if __name__ == '__main__':
    main()
