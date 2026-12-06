"""Simulate transmission edge scans (foil) for testing PRISM's KK f'/f'' tool.

Writes <name>_transmission.dat with columns
    energy_eV  I0  I_trans  mu_t  mu_t_err
Counts are Poisson; mu_t = ln(I0/I) with propagated error.  The 'true'
absorption is the Chantler f'' table convolved with a Lorentzian (core-hole
+ monochromator) broadening and shifted by `shift` eV (a mono calibration
error you can test the ΔE correction against), plus a smooth pre-edge slope.
Run:  python make_sim_edges.py   (needs prism installed)
"""
import os
import numpy as np
from prism.core import kk

EDGES = {  # name: (Z, shell, scan_lo, scan_hi, mono shift eV, broadening FWHM eV, mu*t edge step)
    'Au_L3': (79, 'L3', 11720, 12420, +2.5, 6.0, 1.0),
    'Ru_K':  (44, 'K',  21900, 22700, -3.0, 9.0, 1.2),
    'Ag_K':  (47, 'K',  25300, 26100, +1.5, 11.0, 1.2),
}
I0_PER_PT = 2.0e6
rng = np.random.default_rng(20261206)


def grid(lo, hi, edge):
    segs = [np.arange(lo, edge - 40, 5.0), np.arange(edge - 40, edge - 30, 2.0),
            np.arange(edge - 30, edge + 30, 1.0), np.arange(edge + 30, edge + 60, 2.0),
            np.arange(edge + 60, hi + 1e-6, 5.0)]
    return np.unique(np.concatenate(segs))


def true_mu(Z, edge, E, shift, fwhm, step):
    fine = np.arange(E.min() - 600, E.max() + 600, 0.25)
    _, f2 = kk.tabulated(Z, fine)
    mu = f2 / fine
    g = fwhm / 2
    k = np.arange(-40 * g, 40 * g + 0.25, 0.25)
    lor = g / np.pi / (k ** 2 + g ** 2); lor /= lor.sum()
    mu_b = np.convolve(mu, lor, mode='same')
    m = np.interp(E - shift, fine, mu_b)
    pre = np.interp(edge - 60, fine, mu_b)
    post = np.interp(edge + 60, fine, mu_b)
    return m * step / (post - pre)


here = os.path.dirname(os.path.abspath(__file__))
for name, (Z, shell, lo, hi, shift, fwhm, step) in EDGES.items():
    edge = kk.edge_energy_eV(Z, shell)
    E = grid(lo, hi, edge)
    mu = true_mu(Z, edge, E, shift, fwhm, step)
    mu = mu + 0.15 + 2e-4 * (E - E.mean())          # smooth background (sample/windows)
    I0 = rng.poisson(I0_PER_PT * (1 + 0.1 * np.sin((E - lo) / 150)), E.size).astype(float)
    I = rng.poisson(I0 * np.exp(-mu)).astype(float)
    mut = np.log(I0 / I)
    err = np.sqrt(1 / I0 + 1 / I)
    with open(os.path.join(here, f'{name}_transmission.dat'), 'w') as fh:
        fh.write(f'# simulated {name} foil, edge {edge:.1f} eV, mono shift {shift:+.1f} eV, '
                 f'step mu*t={step}\n# energy_eV I0 I_trans mu_t mu_t_err\n')
        for row in zip(E, I0, I, mut, err):
            fh.write('%.2f %.0f %.0f %.5f %.5f\n' % row)
    print(name, E.size, 'points', f'{E[0]:.0f}-{E[-1]:.0f} eV', 'median err %.4f' % np.median(err))
