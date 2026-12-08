"""Command-line interface:  prism-cli <command> ...   (python -m prism.cli too).

Commands (all print a JSON summary on stdout, so they chain in shell scripts / pipelines):

  edge-info  Au L3                         edge energy
  fpfpp      Au L3 --emin 11.8 --emax 12.0 [--n 201] [--out table.dat]
                                           tabulated f', f'' on an energy grid (keV)
  kk         scan.dat --element Au --edge L3 [--signal transmission|fluorescence|mu]
             [--cols 0,1,2] [--units auto|eV|keV] [--de 0] [--baseline offset] [--out kk.dat]
                                           f'/f'' from a measured edge (Kramers-Kronig)
  db         list                          saved f'/f'' calculations
  fluor      FILES... --element "Au L3" --method plateau|xrf|absorption --qrange 0.1,0.145
             [--xrf xrf.dat --xrf-cols 0,1[,2]] --out-dir DIR
                                           write fluorescence-subtracted copies of the files
  damage     FILES... [--bins 40] [--qrange a,b] [--tol 0.002] [--no-rescale] [--out report.json]
                                           beam-damage / time-evolution check: are repeated frames
                                           at one energy statistically equivalent?  (time stamps
                                           if present, else frame number / file-name order)
  energy-time FILES... [--bins 40] [--qrange a,b] [--margin 0.01] [--no-rescale]
             [--element "Au L3" ...] [--out report.json]
                                           energy dependence vs time evolution in an energy scan
                                           (drift bound, early/late halves, revisited energies);
                                           with --element also decomposes early and late halves
  suggest-energy [FILES...] --element "Au L3" [--kk ...] [--emin keV --emax keV] [--step-ev 5]
             [--exclude-ev 2] [--target 0.1] [--exposure 1] [--dose-boost 0] [--criterion variance|logdet]
             [--initial N] [--out report.json]
                                           which energy to measure next for an unambiguous
                                           decomposition (--initial N: starting energies, no data)
  decompose  FILES... --element "Au L3" [--element ...] [--kk FILE.dat:Au:L3:transmission | --kk-db NAME]
             [--subtract plateau --fluor-q 0.1,0.145] [--qrange a,b] [--n-points N]
             [--method WLS|OLS] [--no-nonneg] [--cs] [--ima] --out result.npz
                                           partial intensities per q
  ift        result.npz --dmax 100 [--nr 200] --out ift.npz
                                           p(r) of the partials

Exit status is non-zero with a message on stderr if anything fails.
"""

from __future__ import annotations

import argparse
import json
import sys

import numpy as np

from . import api


def _floats(s: str) -> tuple[float, ...]:
    return tuple(float(x) for x in s.split(','))


def _ints(s: str) -> tuple[int, ...]:
    return tuple(int(x) for x in s.split(','))


def _out(obj) -> None:
    print(json.dumps(obj, indent=2, default=lambda o: o.tolist() if isinstance(o, np.ndarray) else str(o)))


def _kk_summary(res, extra=None) -> dict:
    Ed = np.linspace(res.edge_eV - 40, res.edge_eV + 60, 400)
    fp, _ = res.evaluate(Ed)
    i = int(np.argmin(fp))
    lo, hi = res.usable_range_eV
    d = dict(Z=res.Z, shell=res.shell, edge_eV=res.edge_eV, dE_eV=res.dE_eV, scale=res.scale,
             offset=res.offset, rms_pre=res.rms_pre, rms_post=res.rms_post,
             fprime_min=float(fp[i]), fprime_min_eV=float(Ed[i]),
             usable_range_eV=[lo, hi], warnings=[list(w) for w in res.warnings])
    d.update(extra or {})
    return d


def _elements_from_args(args):
    els = []
    for spec in args.element:
        els.append(spec)
    # attach KK results
    if getattr(args, 'kk', None):
        for item in args.kk:
            path, el, edge, *rest = item.split(':')
            sig = rest[0] if rest else 'transmission'
            res = api.kk_from_file(path, el, edge, signal=sig)
            els = [dict(api.resolve_element(e), kk=res) if (api.resolve_element(e)['Z'], api.resolve_element(e)['shell'])
                   == (res.Z, res.shell) else e for e in els]
    if getattr(args, 'kk_db', None):
        for name in args.kk_db:
            res = api.kk_from_db(name)
            els = [dict(api.resolve_element(e), kk=res) if (api.resolve_element(e)['Z'], api.resolve_element(e)['shell'])
                   == (res.Z, res.shell) else e for e in els]
    return els


def cmd_edge_info(a):
    el = api.resolve_element((a.element, a.edge))
    _out({'symbol': el['symbol'], 'Z': el['Z'], 'edge': el['shell'], 'energy_keV': el['edge_keV'],
          'energy_eV': el['edge_keV'] * 1000})


def cmd_fpfpp(a):
    E = np.linspace(a.emin, a.emax, a.n)
    fp, fpp = api.fp_fpp((a.element, a.edge), E)
    if a.out:
        np.savetxt(a.out, np.column_stack([E, fp, fpp]), fmt='%.6f', header='E_keV fprime fdoubleprime')
    _out({'n': int(a.n), 'out': a.out, 'fprime_min': float(fp.min()), 'fdoubleprime_max': float(fpp.max())})


def cmd_kk(a):
    cols = _ints(a.cols)
    res = api.kk_from_file(a.file, a.element, a.edge, signal=a.signal, columns=cols,
                           energy_units=a.units, dE_eV=a.de, baseline=a.baseline,
                           pre_win=_floats(a.pre) if a.pre else None,
                           post_win=_floats(a.post) if a.post else None,
                           taper_eV=a.taper, smooth_pts=a.smooth, edge_zone_eV=a.zone)
    if a.out:
        api.save_kk_table(a.out, res)
    _out(_kk_summary(res, {'out': a.out}))


def cmd_db(a):
    ents = api.kk_db_entries(a.dir)
    _out([{k: e[k] for k in ('name', 'element', 'Z', 'shell', 'saved', 'path')} for e in ents])


def _load_xrf(a):
    if not a.xrf:
        return None
    from .core import kk as _k
    d, _ = _k.read_columns(a.xrf)
    cols = _ints(a.xrf_cols)
    E = d[:, cols[0]] * (1.0 if np.nanmedian(d[:, cols[0]]) < 200 else 1e-3)
    return dict(energy_keV=E, signal=d[:, cols[1]], i0=d[:, cols[2]] if len(cols) > 2 else None)


def cmd_fluor(a):
    import os
    ds = api.load_datasets(a.files)
    out, info = api.subtract_fluorescence(ds, a.element, method=a.method, q_range=_floats(a.qrange),
                                          xrf=_load_xrf(a), element_index=a.element_index)
    os.makedirs(a.out_dir, exist_ok=True)
    written = []
    for d in out:
        base = os.path.splitext(os.path.basename(d['path']))[0]
        if d.get('frame') is not None:
            base += f"_f{d['frame']:04d}"
        p = os.path.join(a.out_dir, f'{base}_fsub.dat')
        np.savetxt(p, np.column_stack([d['q'], d['I'], d['sigma']]), fmt='%.8g',
                   header=f"energy {d['energy']:.6f}\nq I sigma  (fluorescence shift {d.get('fluor_shift', 0):.6g} removed)")
        written.append(p)
    info = {k: v for k, v in info.items() if k not in ('plateau', 'shape')}
    info['files'] = written
    _out(info)


def cmd_damage(a):
    ds = api.load_datasets(a.files)
    res = api.check_stability(ds, energy_tol_keV=a.tol, n_bins=a.bins, q_range=_floats(a.qrange) if a.qrange else None,
                              rescale_sigma=not a.no_rescale)
    rows = api.stability_summary(res)
    for r, g in zip(rows, res['groups']):
        r['files'] = [ds[i]['path'] + (f"#{ds[i]['frame']}" if ds[i].get('frame') is not None else '')
                      for i in g['indices']]
    out = dict(groups=rows)
    if a.out:
        with open(a.out, 'w') as fh:
            json.dump(out, fh, indent=1, default=float)
        out['report'] = a.out
    if not a.verbose:
        for r in rows:
            r.pop('files', None)
    _out(out)


def cmd_energy_time(a):
    ds = api.load_datasets(a.files)
    qr = _floats(a.qrange) if a.qrange else None
    res = api.check_energy_time(ds, n_bins=a.bins, q_range=qr, rescale_sigma=not a.no_rescale,
                                margin=a.margin)
    out = api.energy_time_summary(res)
    if a.element:
        sp = api.split_half_decompose(ds, a.element, q_range=qr, rescale_sigma=not a.no_rescale)
        c = sp['compare']
        out['split_half'] = dict(partials=list(c['names']), chi2_red=c['chi2_red'].tolist(),
                                 late_vs_early_slope=c['mean_ratio'].tolist(),
                                 sigma_scale=sp['sigma_scale'])
    if a.out:
        with open(a.out, 'w') as fh:
            json.dump(out, fh, indent=1, default=float)
        out['report'] = a.out
    _out(out)


def cmd_suggest_energy(a):
    ds = api.load_datasets(a.files) if a.files else []
    els = _elements_from_args(a)
    r = api.suggest_energy(ds, els, e_min=a.emin, e_max=a.emax, step_eV=a.step_ev,
                           exclude_eV=a.exclude_ev, targets=a.target, exposure=a.exposure,
                           dose_boost=a.dose_boost, criterion=a.criterion, initial=a.initial)
    out = api.suggest_summary(r)
    if a.out:
        with open(a.out, 'w') as fh:
            json.dump(out, fh, indent=1, default=float)
        out['report'] = a.out
    _out(out)


def cmd_decompose(a):
    ds = api.load_datasets(a.files)
    els = _elements_from_args(a)
    info = None
    if a.subtract:
        ds, info = api.subtract_fluorescence(ds, els, method=a.subtract, q_range=_floats(a.fluor_q),
                                             xrf=_load_xrf(a), element_index=a.element_index)
    res = api.decompose(ds, els, q_range=_floats(a.qrange) if a.qrange else None, n_points=a.n_points,
                        method=a.method, nonneg=not a.no_nonneg, enforce_cs=a.cs, ima=a.ima)
    if info:
        res['fluorescence'] = {k: v for k, v in info.items() if k not in ('plateau', 'shape')}
    api.save_result(a.out, res)
    _out({'out': a.out, 'names': res['names'], 'n_q': int(len(res['q'])), 'n_energies': int(len(res['energies_keV'])),
          'condition': res['condition'], 'elements': res['elements'],
          'median_chi2_red': None if res['chi2_red_q'] is None else float(np.nanmedian(res['chi2_red_q']))})


def cmd_ift(a):
    res = api.load_result(a.result)
    ift = api.run_ift(res, a.dmax, n_r=a.nr, fit_bg=a.fit_bg)
    api.save_result(a.out, {k: (np.asarray(v) if isinstance(v, (list, np.ndarray)) else v) for k, v in ift.items()})
    _out({'out': a.out, 'dmax': a.dmax, 'n_r': a.nr})


def build_parser() -> argparse.ArgumentParser:
    p = argparse.ArgumentParser(prog='prism-cli', description='PRISM command line (see module docstring).')
    sub = p.add_subparsers(dest='cmd', required=True)

    s = sub.add_parser('edge-info'); s.add_argument('element'); s.add_argument('edge'); s.set_defaults(f=cmd_edge_info)

    s = sub.add_parser('fpfpp'); s.add_argument('element'); s.add_argument('edge')
    s.add_argument('--emin', type=float, required=True); s.add_argument('--emax', type=float, required=True)
    s.add_argument('--n', type=int, default=201); s.add_argument('--out'); s.set_defaults(f=cmd_fpfpp)

    s = sub.add_parser('kk'); s.add_argument('file')
    s.add_argument('--element', required=True); s.add_argument('--edge', required=True)
    s.add_argument('--signal', default='transmission', choices=api._SIGNALS)
    s.add_argument('--cols', default='0,1,2', help='zero-based: energy,a[,b]')
    s.add_argument('--units', default='auto', choices=['auto', 'eV', 'keV'])
    s.add_argument('--de', type=float, default=0.0, help='energy shift (eV)')
    s.add_argument('--baseline', default='offset', choices=list(api._BASELINES))
    s.add_argument('--pre', help='lo,hi (eV rel. to edge)'); s.add_argument('--post', help='lo,hi')
    s.add_argument('--taper', type=float, default=15.0); s.add_argument('--smooth', type=int, default=1)
    s.add_argument('--zone', type=float, default=50.0); s.add_argument('--out'); s.set_defaults(f=cmd_kk)

    s = sub.add_parser('db'); s.add_argument('action', choices=['list']); s.add_argument('--dir')
    s.set_defaults(f=cmd_db)

    def common_fluor(s):
        s.add_argument('--xrf'); s.add_argument('--xrf-cols', default='0,1', help='energy,counts[,i0] (zero-based)')
        s.add_argument('--element-index', type=int, default=0)

    s = sub.add_parser('fluor'); s.add_argument('files', nargs='+')
    s.add_argument('--element', action='append', required=True)
    s.add_argument('--method', default='plateau', choices=['plateau', 'xrf', 'absorption'])
    s.add_argument('--qrange', default='0.1,0.145'); s.add_argument('--out-dir', required=True)
    common_fluor(s); s.set_defaults(f=cmd_fluor)

    s = sub.add_parser('damage'); s.add_argument('files', nargs='+')
    s.add_argument('--bins', type=int, default=40); s.add_argument('--qrange')
    s.add_argument('--tol', type=float, default=0.002, help='energy tolerance (keV) for "same energy"')
    s.add_argument('--no-rescale', action='store_true', help='do not rescale sigma to chi2_red=1 on early frames')
    s.add_argument('--verbose', action='store_true', help='list the files of every group')
    s.add_argument('--out'); s.set_defaults(f=cmd_damage)

    s = sub.add_parser('energy-time'); s.add_argument('files', nargs='+')
    s.add_argument('--bins', type=int, default=40); s.add_argument('--qrange')
    s.add_argument('--margin', type=float, default=0.01, help='equivalence margin for revisited energies')
    s.add_argument('--no-rescale', action='store_true'); s.add_argument('--element', action='append')
    s.add_argument('--out'); s.set_defaults(f=cmd_energy_time)

    s = sub.add_parser('suggest-energy'); s.add_argument('files', nargs='*')
    s.add_argument('--element', action='append', required=True)
    s.add_argument('--kk', action='append'); s.add_argument('--kk-db', action='append')
    s.add_argument('--emin', type=float); s.add_argument('--emax', type=float)
    s.add_argument('--step-ev', type=float, default=5.0); s.add_argument('--exclude-ev', type=float, default=2.0)
    s.add_argument('--target', type=float, default=0.10, help='wanted relative error of the resonant partials')
    s.add_argument('--exposure', type=float, default=1.0); s.add_argument('--dose-boost', type=float, default=0.0)
    s.add_argument('--criterion', default='variance', choices=['variance', 'logdet'])
    s.add_argument('--initial', type=int, help='N starting energies (no data needed)')
    s.add_argument('--out'); s.set_defaults(f=cmd_suggest_energy)

    s = sub.add_parser('decompose'); s.add_argument('files', nargs='+')
    s.add_argument('--element', action='append', required=True, help="e.g. 'Au L3' (repeat for 2-3 elements)")
    s.add_argument('--kk', action='append', help='FILE:El:Edge[:signal] use a measured edge instead of tables')
    s.add_argument('--kk-db', action='append', help='name of a saved f\'/f\'\' calculation')
    s.add_argument('--subtract', choices=['plateau', 'xrf', 'absorption'], help='fluorescence method first')
    s.add_argument('--fluor-q', default='0.1,0.145')
    s.add_argument('--qrange'); s.add_argument('--n-points', type=int)
    s.add_argument('--method', default='WLS', choices=['WLS', 'OLS'])
    s.add_argument('--no-nonneg', action='store_true'); s.add_argument('--cs', action='store_true')
    s.add_argument('--ima', action='store_true', help='Isotropic Monodisperse Approximation: force I_RM^2 = I_MM*I_RR')
    s.add_argument('--out', required=True); common_fluor(s); s.set_defaults(f=cmd_decompose)

    s = sub.add_parser('ift'); s.add_argument('result')
    s.add_argument('--dmax', type=float, required=True); s.add_argument('--nr', type=int, default=200)
    s.add_argument('--fit-bg', action='store_true'); s.add_argument('--out', required=True)
    s.set_defaults(f=cmd_ift)
    return p


def main(argv=None) -> int:
    args = build_parser().parse_args(argv)
    try:
        args.f(args)
    except Exception as ex:                       # clean message, non-zero exit
        print(f'prism-cli {args.cmd}: error: {ex}', file=sys.stderr)
        return 1
    return 0


if __name__ == '__main__':
    sys.exit(main())
