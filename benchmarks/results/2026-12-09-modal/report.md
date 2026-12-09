| GPU | baths | mode | processes | cold total (s) | warm total (s) | warm ground (s) | warm Lehmann (s) | H applications | pool held (GiB) | warm $ / solve |
|---|---:|---|---:|---:|---:|---:|---:|---:|---:|---:|
| A100 80GB PCIe | 8 | optimized | 1 | 8.50 | 0.25 (0.25–0.26) | 0.08 (0.08–0.08) | 0.14 (0.14–0.14) | 405 | 0.0 | 0.0002 |
| H100 80GB HBM3 | 8 | optimized | 1 | 9.47 | 0.33 (0.30–0.35) | 0.12 (0.11–0.14) | 0.17 (0.16–0.17) | 405 | 0.0 | 0.0004 |
| L4 | 8 | optimized | 1 | 12.72 | 0.47 (0.47–0.47) | 0.15 (0.15–0.15) | 0.28 (0.28–0.29) | 405 | 0.0 | 0.0001 |
| A100 80GB PCIe | 12 | default | 2 | 42.12 (40.78–43.46) | 31.87 (31.84–31.89) | 10.76 (10.74–10.79) | 21.02 (21.02–21.02) | 635 | 9.6 | 0.0221 |
| A100-SXM4-80GB | 12 | default | 1 | 45.13 | 31.51 | 10.55 | 20.86 | 635 | 9.6 | 0.0219 |
| H100 80GB HBM3 | 12 | default | 3 | 22.04 (20.69–22.93) | 13.30 (13.27–13.32) | 4.36 (4.35–4.37) | 8.88 (8.83–8.89) | 635 | 9.6 | 0.0146 |
| L4 | 12 | default | 3 | 113.18 (108.33–116.69) | 100.69 (94.71–101.30) | 36.55 (34.01–37.10) | 64.01 (60.57–64.07) | 635 | 9.6 | 0.0224 |
| A100 80GB PCIe | 12 | optimized | 1 | 31.39 | 19.96 | 2.85 | 17.03 | 536 | 9.6 | 0.0139 |
| A100-SXM4-80GB | 12 | optimized | 2 | 29.61 (28.60–30.61) | 19.68 (19.64–19.72) | 2.77 (2.77–2.78) | 16.83 (16.80–16.86) | 536 | 9.6 | 0.0137 |
| H100 80GB HBM3 | 12 | optimized | 3 | 16.75 (16.59–18.22) | 8.39 (8.38–8.65) | 1.29 (1.28–1.34) | 7.04 (7.03–7.14) | 536 | 9.6 | 0.0092 |
| L4 | 12 | optimized | 3 | 77.05 (73.07–79.10) | 61.51 (61.21–63.70) | 11.28 (11.04–11.40) | 50.11 (50.04–52.16) | 526 | 9.6 | 0.0137 |
| A100-SXM4-80GB | 13 | default | 1 | 158.80 | – | – | – | 750 | 37.5 | 0.1103 |
| H100 80GB HBM3 | 13 | default | 1 | 69.97 | – | – | – | 760 | 37.5 | 0.0768 |
| H100 80GB HBM3 | 13 | grid | 1 | 100.75 | – | – | – | – | 12.6 | 0.1105 |

| GPU | baths | sector dimension | median time per H application (ms) |
|---|---:|---:|---:|
| A100 80GB PCIe | 8 | 676,732 | 0.09 |
| H100 80GB HBM3 | 8 | 676,732 | 0.08 |
| L4 | 8 | 676,732 | 0.18 |
| A100 80GB PCIe | 12 | 150,279,750 | 26.57 |
| H100 80GB HBM3 | 12 | 150,279,750 | 10.07 |
| L4 | 12 | 150,279,750 | 93.86 |
| A100-SXM4-80GB | 13 | 583,420,860 | 108.20 |
| H100 80GB HBM3 | 13 | 583,420,860 | 42.82 |

Accuracy (every run, every repeat):
- 8 baths: {'runs': 9, 'energy_spread': 3.552713678800501e-15, 'energy_vs_reference': 7.105427357601002e-15, 'max_green_difference': 5.724141984811814e-13, 'max_zeroth_moment_error': 1.1102230246251565e-15, 'max_residual': 7.320170983621394e-11, 'all_converged': True, 'devices': ['A100 80GB PCIe', 'H100 80GB HBM3', 'L4'], 'modes': ['optimized']}
- 12 baths: {'runs': 36, 'energy_spread': 1.4210854715202004e-14, 'energy_vs_reference': 1.0658141036401503e-14, 'max_green_difference': 1.8496378740580535e-11, 'max_zeroth_moment_error': 9.992007221626409e-16, 'max_residual': 8.973181682549787e-11, 'all_converged': True, 'devices': ['A100 80GB PCIe', 'A100-SXM4-80GB', 'H100 80GB HBM3', 'L4'], 'modes': ['default', 'optimized']}
- 13 baths: {'runs': 3, 'energy_spread': 1.0658141036401503e-14, 'energy_vs_reference': 9.592326932761353e-14, 'max_green_difference': 2.2522011156080757e-12, 'max_zeroth_moment_error': 1.7486015584066928e-15, 'max_residual': 6.909087571570063e-11, 'all_converged': True, 'devices': ['A100-SXM4-80GB', 'H100 80GB HBM3'], 'modes': ['default', 'grid']}
