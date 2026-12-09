"""Analytically prescribed paired one-band plaquette used for the timing benchmarks.

A synthetic, fixed-bath test Hamiltonian, not a fitted or self-consistent bath. The four
cluster sites form a 2x2 plaquette with U/t = 8, mu/t = 2, nearest-neighbour hopping t = 1
and diagonal hopping t' = -0.3. Each C2v mirror irrep gets one bath orbital per energy node
of a Gauss-Legendre rule for a uniform distribution on [-sqrt(3), sqrt(3)] t. For node
energy e and probability weight w the hybridization is 0.4 sqrt(2w) and the anomalous
coupling s (0.07 + 0.03 e) sqrt(2w), both times the irrep's mirror sign pattern, with
s = 0, +1, -1, 0 for the four irreps (a d-wave-like pairing source).

    nodes=2 -> 8 baths   (R0, Sz=0 sector: 676,732 states)
    nodes=3 -> 12 baths  (150,279,750 states)
    nodes=3, extra=1 -> 13 baths: one more A1 level at +0.41 t coupled with 0.23 t to every
                        site (583,420,860 states)
    nodes=3, antinodal=True -> 14 baths: one more level at +0.41 t in each of the x-odd and
                        y-odd irreps (the (pi,0) and (0,pi) cluster momenta), hybridization
                        0.23 t and anomalous coupling -/+ 0.23 (0.07 + 0.03*0.41)/0.4 t times
                        the irrep's sign pattern. The pair keeps the x<->y exchange symmetry
                        (2,268,821,720 states).

The README timings for 12 and 13 baths were measured on this problem.
"""
import numpy as np

from gpu_ed.impurity import Impurity

SITES = [(0, 0, 0), (1, 0, 0), (0, 1, 0), (1, 1, 0)]
_EXTRA = [(0.41, 0.23), (-0.63, 0.19), (0.77, 0.17), (-0.92, 0.13)]   # (level, coupling) per extra A1 orbital


def prescribed_plaquette(nodes=3, extra=0, U=8.0, antinodal=False):
    if nodes < 1 or not 0 <= extra <= len(_EXTRA):
        raise ValueError(f'need nodes >= 1 and 0 <= extra <= {len(_EXTRA)}')
    energies, weights = np.polynomial.legendre.leggauss(nodes)
    energies, weights = energies * np.sqrt(3.0), weights / 2.0
    nb = 4 * nodes + extra + (2 if antinodal else 0)
    M = 4 + nb
    h = np.zeros((M, M))
    pair = np.zeros((M, M))
    h[:4, :4] = [[-2, -1, -1, 0.3], [-1, -2, 0.3, -1], [-1, 0.3, -2, -1], [0.3, -1, -1, -2]]
    labels = []
    for label in range(4):
        px, py = divmod(label, 2)
        pattern = np.array([(-1) ** (x * px + y * py) for x, y, _ in SITES])
        for n, (e, w) in enumerate(zip(energies, weights)):
            b = 4 + label * nodes + n
            scale = np.sqrt(2 * w) * pattern
            h[b, b] = e
            h[:4, b] = h[b, :4] = 0.4 * scale
            pair[:4, b] = pair[b, :4] = (py - px) * (0.07 + 0.03 * e) * scale
            labels.append(px | (py << 1))   # solver convention: bit 0 x-odd, bit 1 y-odd
    for k in range(extra):
        b = 4 + 4 * nodes + k
        level, coupling = _EXTRA[k]
        h[b, b] = level
        h[:4, b] = h[b, :4] = coupling
        labels.append(0)
    if antinodal:
        level, coupling = _EXTRA[0]
        for k, (px, py) in enumerate([(1, 0), (0, 1)]):
            b = 4 + 4 * nodes + extra + k
            pattern = np.array([(-1) ** (x * px + y * py) for x, y, _ in SITES])
            h[b, b] = level
            h[:4, b] = h[b, :4] = coupling * pattern
            pair[:4, b] = pair[b, :4] = (py - px) * (0.07 + 0.03 * level) * (coupling / 0.4) * pattern
            labels.append(px | (py << 1))
    return Impurity(4, nb, h, h.copy(), pair, np.full(4, U), SITES, bath_labels=labels)
