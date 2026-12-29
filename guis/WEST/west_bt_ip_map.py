#!/usr/bin/env python
"""Find (Bt, Ip) combinations where the EC absorption sits on the q = 2 surface
and the ECE channels cover the HFS q = 2 region.

Uses the same models as west_hcd_location.py:
  q profile   : measured q of the shot, scaled as Bt/Ip (profile shape fixed)
  EC location : cold O-mode ray (refraction; --straight for a straight beam),
                relativistic + Doppler shifted resonance
  ECE channels: RPOS of the shot scaled as Bt (ECE01-16)

The EC position is compared with q = 2 on the flux-surface label rho (minor radius),
not at the mid-plane: with a poloidal angle, or with the absorption on the LFS, the EC
point lies on the q = 2 surface away from the HFS mid-plane. R_q2 and the right panel
use the HFS mid-plane, where the ECE channels see the surface; the EC flux surface is
drawn there too, and the actual absorption point (R_EC, Z_EC) is printed.

Colour map (--color) : LH quantities from the heuristic LH model of west_hcd_location.py
(accessibility with a margin, n|| upshift bound, ELD on the first pass, multi-pass rest with
dP/dV ~ ne Te; calibrated with WEST 2026 #66013-66028), for the ne, Te profiles of the shot or as changed with
--nbar, --te0, --alpha-n, --alpha-t, and the LH settings --plh1, --plh2, --npar1, --npar2 :
  lh-q2       LH power absorbed inside q = 2 [MW]   (default)
  lh-pabs     LH power absorbed [MW] (accessible fraction of the spectrum x P_LH)
  lh-rho50    median rho of the LH deposition (smaller : more central)
  lh-rho16    rho inside which the innermost 16 % of the absorbed LH power is deposited
  lh-current  LH driven current [kA] = lh_eta P_abs / (nbar R)
  ec          EC position against q = 2 [cm] (the earlier map)

Error range of the matched Ip (at the --bt-points and as a band along the line).
Each source moves the EC point against q = 2 by dd; the Ip that puts it back on
q = 2 changes by -dd / (d dev / d Ip). Sources are added in quadrature, separately
for + and - :
  toroidal / poloidal angle : launcher calibration +-0.4 / +-0.6 deg (Delpech 2026)
  R_axis, Z_axis            : plasma position, --dr-axis / --dz-axis [cm] (ASSUMED 1 cm)
  ne profile (refraction)   : the ray depends on the ne profile, which is not measured
                              (analytic shape scaled to nbar): peaking alpha_n 0.25-1.0
                              and nbar +-15 %. With --straight this term is replaced by
                              the one-sided difference ray - straight beam.
  Doppler                   : resonant v||/v_te between --u-range (default 2-3)
  q profile model           : q = 2 radius +- --q2-err [cm] (default 1.5 cm, from the
                              check of the Bt/Ip scaling against other shots)
The nominal point uses the ray (refraction) with u = 2.5.

EC hardware (Delpech et al. FED 2023, IEEE TPS 2026; see west_hcd_location.py):
  104.9 GHz O1 from the equatorial steering mirror (Z = 0), angles set before the
  shot, calibration error +-0.4 deg toroidal / +-0.6 deg poloidal. Only (0, 0) has
  been used on plasma so far: an ECCD angle needs a new polariser setting (ECPOL).

usage
  python west_bt_ip_map.py --shot 63702 --time 8
  python west_bt_ip_map.py --shot 63702 --time 8 --offset 3      # EC 3 cm inside q = 2
  python west_bt_ip_map.py --shot 63702 --time 8 --ec-tor 15     # with a toroidal angle
  python west_bt_ip_map.py --shot 63702 --time 8 --ec-tor 15 --ec-pol -10 --bt-points 3.4 3.5 3.6 3.7
  python west_bt_ip_map.py --shot 63702 --time 8 --dr-axis 2 --dz-axis 2 --q2-err 2
  python west_bt_ip_map.py --shot 63702 --time 8 --color lh-rho50 --plh1 1.5 --plh2 1.5 --nbar 3.0
"""
import argparse
import os
from dataclasses import replace

import numpy as np
import matplotlib
import matplotlib.ticker
import matplotlib.patheffects as pe

import west_hcd_location as w


_EC_CACHE = {}


def ec_cached(p):
    """EC absorption point; it does not depend on Ip (or q), so it is cached on the other inputs."""
    key = tuple((k, v) for k, v in vars(p).items() if k not in ('ip', 'prof', 'q0'))
    if key not in _EC_CACHE:
        _EC_CACHE[key] = w.ec_location(p)
    return _EC_CACHE[key]


# --color : grid key, colour bar label, scale, colour map
COLOR_MAPS = {
    'lh-q2': ('lh-q2', 'LH power absorbed inside q=2 [MW]', 1.0, 'viridis'),
    'lh-pabs': ('lh-pabs', 'LH power absorbed [MW]', 1.0, 'viridis'),
    'lh-rho50': ('lh-rho50', 'median rho of LH deposition', 1.0, 'viridis_r'),
    'lh-rho16': ('lh-rho16', 'rho reached by the inner 16 % of LH power', 1.0, 'viridis_r'),
    'lh-current': ('lh-current', 'LH driven current [kA]', 1.0, 'viridis'),
    'ec': ('d', 'EC position against q=2 [cm]  (negative : outside)', 100.0, 'RdBu_r'),
}


def evaluate(base, bt, ip, cover, offset=0.0, frac=None):
    """Positions for one (Bt, Ip): q = 2 (HFS mid-plane), EC absorption, ECE coverage."""
    p = replace(base, bt=bt, ip=ip)
    rq = w.q_surface(p, 2.0)
    ec = ec_cached(p)
    out = dict(rho_q2=rq, R_q2=np.nan, shear=np.nan, R_ec=ec['R'], rho_ec=ec['rho'], Z_ec=ec['Z'],
               R_ec_mid=p.raxis - ec['rho'] * p.a, side=ec['side'], d=np.nan, n_ch=0, inner=np.nan, outer=np.nan, q0=np.nan,
               dev=np.nan, iec=np.nan, ienc=np.nan, ds=np.nan, dr=np.nan)
    out['q0'] = float(w.q_profile(p, 0.0)[0])
    # LH (heuristic model) : absorbed power (accessible part), power inside q = 2 (0 without a q < 2 region), median rho, current
    lh = w.lh_model(p)
    drho = lh['rho'][0] - lh['rho'][1]
    out['lh-pabs'] = lh['ptot'] * lh['absorbed']
    if np.isfinite(rq):
        out['lh-q2'] = lh['ptot'] * float(np.sum(lh['dep'][lh['rho'] <= rq]) * drho)
    else:      # no q=2 surface : 0 if q > 2 everywhere, all the absorbed power if q < 2 everywhere
        out['lh-q2'] = out['lh-pabs'] if float(w.q_profile(p, 1.0)[0]) < 2 else 0.0
    out['lh-rho50'] = lh['rho50']
    out['lh-rho16'] = lh['rho16']
    out['lh-current'] = p.lh_eta * 1e19 * out['lh-pabs'] * 1e6 / (p.nbar * 1e19 * p.raxis) / 1e3
    if not np.isfinite(rq):
        return out
    rr = np.array([rq - 0.01, rq + 0.01])
    q = w.q_profile(p, rr)[0]
    out['shear'] = rq / 2.0 * (q[1] - q[0]) / (rr[1] - rr[0])
    out['R_q2'] = p.raxis - rq * p.a
    # EC position relative to q = 2 along the minor radius [m]; positive = inside (q < 2)
    if np.isfinite(ec['rho']):
        out['d'] = (rq - ec['rho']) * p.a
        # deviation from the wanted position : offset [m] inside q = 2, or EC at rho = frac * rho(q=2)
        out['dev'] = out['d'] - (offset if frac is None else (1 - frac) * rq * p.a)
        # counter-ECCD inside q = 2 (cylindrical estimate) : s = 2 (1 - j/<j>), <j> -> <j> (1 - I_EC / I_enc)
        kfac = (1 + p.kappa ** 2) / 2
        bth = w.q_profile(p, rq)[1]
        out['ienc'] = float(2 * np.pi * rq * p.a * np.sqrt(kfac) * bth / w.MU0) / 1e3      # [kA] inside q = 2
        out['iec'] = float(w.eccd_current(p, ec))                                          # [kA]
        if out['d'] > 0 and out['ienc'] > 0:
            x = out['iec'] / out['ienc']
            out['ds'] = -2 * (1 - out['shear'] / 2) * x          # change of the shear at q = 2
            out['dr'] = -x * rq * p.a / max(out['shear'], 0.05)  # shift of q = 2 [m] (negative : inward)
    # ECE channels (valid in the shot) scaled with Bt
    pr = base.prof
    ok = np.isfinite(pr['ece_te'])
    rch = pr['ece_R'][ok] * bt / pr['bt']
    out['n_ch'] = int(np.sum(np.abs(rch - out['R_q2']) <= cover))
    out['inner'] = out['R_q2'] - rch.min() if len(rch) else np.nan   # coverage inside the torus (HFS side of q = 2)
    out['outer'] = rch.max() - out['R_q2'] if len(rch) else np.nan   # coverage towards the axis
    return out


def error_budget(base, bt, ip, cover, offset, frac, err):
    """Error range of the matched Ip at (bt, ip). err = dict(dr, dz, q2, u) [m, m, m, (u0, u1)].
    Returns dict(items={source: (dd list [m], dIp list [MA])}, ip_up, ip_dn, d_up, d_dn) where d is
    the EC position against q = 2 (+ : further inside) and the totals are quadrature sums."""
    e0 = evaluate(base, bt, ip, cover, offset, frac)
    h = 0.002
    slope = (evaluate(base, bt, ip + h, cover, offset, frac)['dev']
             - evaluate(base, bt, ip - h, cover, offset, frac)['dev']) / (2 * h)       # [m / MA]
    da, dp = w.EC_ANGLE_ERR
    variants = {
        f'toroidal +-{da:g} deg': [replace(base, ec_tor=base.ec_tor + sg * da) for sg in (-1, 1)],
        f'poloidal +-{dp:g} deg': [replace(base, ec_pol=base.ec_pol + sg * dp) for sg in (-1, 1)],
        f"R_axis +-{err['dr'] * 100:g} cm": [replace(base, raxis=base.raxis + sg * err['dr']) for sg in (-1, 1)],
        f"Z_axis +-{err['dz'] * 100:g} cm": [replace(base, ec_zl=base.ec_zl - sg * err['dz']) for sg in (-1, 1)],
    }
    if base.ec_refract:
        variants['ne peaking 0.25-1'] = [replace(base, alpha_n=x) for x in (0.25, 1.0)]
        variants['nbar +-15 %'] = [replace(base, nbar=base.nbar * x) for x in (0.85, 1.15)]
    else:
        variants['refraction'] = [replace(base, ec_refract=1)]
    variants.update({
        f"Doppler u {err['u'][0]:g}-{err['u'][1]:g}": [replace(base, ec_u=u) for u in err['u']],
    })
    items = {}
    for name, vs in variants.items():
        items[name] = [evaluate(v, bt, ip, cover, offset, frac)['d'] - e0['d'] for v in vs]
    qname = f"q model +-{err['q2'] * 100:g} cm"
    items[qname] = [err['q2'], -err['q2']]
    out = dict(items={}, slope=slope)
    up = dn = dup = ddn = 0.0
    for name, dd in items.items():
        dd = np.array([x for x in dd if np.isfinite(x)])
        # a shift of q=2 moves the target (frac x q=2 radius) only frac times as much : Ip change scaled
        k = (frac if frac is not None else 1.0) if name == qname else 1.0
        dip = -k * dd / slope if abs(slope) > 1e-3 else np.full_like(dd, np.nan)
        out['items'][name] = (dd, dip)
        if len(dd):
            dup += max(0.0, dd.max()) ** 2
            ddn += max(0.0, -dd.min()) ** 2
            up += max(0.0, np.nanmax(dip)) ** 2
            dn += max(0.0, -np.nanmin(dip)) ** 2
    out.update(ip_up=np.sqrt(up), ip_dn=np.sqrt(dn), d_up=np.sqrt(dup), d_dn=np.sqrt(ddn))
    return out


def match_ip(base, bt, offset, cover, ip_lo, ip_hi, frac=None, shift=0.0):
    """Ip where the EC position is at the wanted place (+ shift [m] further inside), by bisection (nan if none)."""
    f = lambda ip: evaluate(base, bt, ip, cover, offset, frac)['dev'] - shift
    ips = np.linspace(ip_lo, ip_hi, 121)
    v = np.array([f(x) for x in ips])
    idx = np.where(np.isfinite(v[:-1]) & np.isfinite(v[1:]) & (v[:-1] * v[1:] <= 0))[0]
    if len(idx) == 0:
        return np.nan
    a, b = ips[idx[0]], ips[idx[0] + 1]
    for _ in range(50):
        c = 0.5 * (a + b)
        if f(a) * f(c) <= 0:
            b = c
        else:
            a = c
    return 0.5 * (a + b)


def build_parser():
    """Command line options. Returns (parser, names of the west_hcd_location parameters)."""
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument('--shot', type=int, required=True)
    ap.add_argument('--time', type=float, required=True)
    ap.add_argument('--dt', type=float, default=0.25)
    ap.add_argument('--bt-range', nargs=2, type=float, default=[3.2, 3.76])
    ap.add_argument('--ip-range', nargs=2, type=float, default=[0.30, 0.50])
    ap.add_argument('--offset', type=float, default=0.0, help='wanted EC position inside q=2 [cm] (0 : on q=2)')
    ap.add_argument('--frac', type=float, default=None, help='wanted EC position as a fraction of the q=2 minor radius (0 : axis, 1 : q=2); overrides --offset')
    ap.add_argument('--tol', type=float, default=2.0, help='accepted distance from the wanted position [cm]')
    ap.add_argument('--cover', type=float, default=10.0, help='wanted ECE coverage on both sides of q=2 [cm]')
    d = w.Params()
    ap.add_argument('--ec-tor', type=float, default=0.0, help='EC toroidal angle [deg] (+-25 ; only 0 used on plasma so far)')
    ap.add_argument('--ec-pol', type=float, default=0.0, help='EC poloidal angle [deg] (+-25)')
    ap.add_argument('--fec', type=float, default=d.fec, help=f'EC frequency [GHz] (default {d.fec:g})')
    ap.add_argument('--pec', type=float, default=d.pec, help=f'EC power in the plasma [MW], for the ECCD estimate (default {d.pec:g})')
    ap.add_argument('--bt-points', nargs='*', type=float, default=[3.4, 3.45, 3.5, 3.55, 3.6, 3.65, 3.7, 3.75], help='Bt values [T] where the matched Ip is marked')
    ap.add_argument('--inside', type=float, default=0.0, help='also draw the line where the EC is this much further inside q=2 [cm] (0 : none)')
    ap.add_argument('--dr-axis', type=float, default=1.0, help='error of the plasma radial position [cm] (assumed)')
    ap.add_argument('--dz-axis', type=float, default=1.0, help='error of the plasma vertical position [cm] (assumed)')
    ap.add_argument('--q2-err', type=float, default=1.5, help='error of the q=2 radius from the Bt/Ip scaling [cm]')
    ap.add_argument('--straight', action='store_true', help='straight EC beam as the nominal (refraction only as an error)')
    ap.add_argument('--u-range', nargs=2, type=float, default=[2.0, 3.0], help='range of resonant v||/v_te (Doppler shift)')
    ap.add_argument('--color', default='lh-q2', choices=list(COLOR_MAPS), help='quantity of the colour map (default lh-q2)')
    # plasma and LH parameters of west_hcd_location.Params (override the shot values)
    own = {'bt', 'ip', 'prof', 'ec_tor', 'ec_pol', 'fec', 'pec', 'ec_refract'}
    pnames = [k for k in vars(d) if k not in own]
    for k in pnames:
        ap.add_argument('--' + k.replace('_', '-'), type=type(getattr(d, k)), default=argparse.SUPPRESS,
                        help=f'west_hcd_location parameter (default: shot value or {getattr(d, k)})')
    ap.add_argument('--out', type=str, default=None)
    ap.add_argument('--show', action='store_true')
    return ap, pnames


def compute(a, base, log=print, changed=()):
    """Compute the map for the options a (argparse namespace) and the parameters base
    (west_hcd_location.Params with the shot profiles); the tables are printed with log().
    Returns the results for draw(). With P_EC = 0 there is no matched line."""
    cover, offset, tol = a.cover / 100, a.offset / 100, a.tol / 100
    model = 'straight beam' if (not base.ec_refract) else 'with refraction'
    err = dict(dr=a.dr_axis / 100, dz=a.dz_axis / 100, q2=a.q2_err / 100, u=tuple(a.u_range))
    pr = base.prof
    log(f"#{a.shot} t={a.time:g}s  Bt {pr['bt']:.2f} T, Ip {pr['ip']:.3f} MA, Bt/Ip {pr['bt'] / pr['ip']:.2f}, "
          f"R_axis {base.raxis:.3f} m, a {base.a:.3f} m")
    log(f"EC {base.fec:g} GHz, {base.pec:g} MW, toroidal {base.ec_tor:g} / poloidal {base.ec_pol:g} deg, "
          f"mirror R {base.ec_rl:g} m (assumed) Z {base.ec_zl:g} m (equatorial line), {model}")
    log(f"plasma: nbar {base.nbar:.2f}e19 (ne0 {w.ne_profile(base, 0.0) / 1e19:.2f}e19, alpha_n {base.alpha_n:g}), "
          f"Te0 {base.te0:.2f} keV (alpha_T {base.alpha_t:.2f}); LH: FAM {base.plh1:.2f} MW n|| {base.npar1:g}, "
          f"PAM {base.plh2:.2f} MW n|| {base.npar2:g}" + (f"  [changed: {', '.join(changed)}]" if changed else ''))
    for n in w.hardware_warnings(base) + w.ec_notes(base):
        log('  NOTE: ' + n)

    # matched line : Ip(Bt) where the EC position is at the wanted offset
    want = f'{a.offset:+g} cm inside q=2' if a.frac is None else f'at {a.frac:g} x minor radius of q=2'
    log(f"\nEC absorption {want} (EC angles: toroidal {base.ec_tor:g}, poloidal {base.ec_pol:g} deg)")
    log('  Bt[T]  Ip[MA]  Bt/Ip   q0   R_q2[m]  R_EC[m] Z_EC[m]  shear  ECE ch within +-%.0f cm  inner/outer coverage [cm]' % a.cover
          + ('   | ctr-ECCD estimate: EC inside q=2 [cm]  I_EC / I(q<2) [kA]  d(shear)  q=2 shift [cm]' if base.ec_tor != 0 else ''))
    ec_on = base.pec > 0
    if not ec_on:
        log('  EC off (P_EC = 0): no matched line')
    line = []
    bgrid = np.arange(np.ceil(a.bt_range[0] * 20) / 20, a.bt_range[1] + 1e-6, 0.05)
    for bt in (bgrid if ec_on else []):
        ip = match_ip(base, bt, offset, cover, a.ip_range[0] * 0.7, a.ip_range[1] * 1.3, a.frac)
        if not np.isfinite(ip):
            log(f'  {bt:.2f}   no match')
            continue
        e = evaluate(base, bt, ip, cover, offset, a.frac)
        ok = e['inner'] >= cover and e['outer'] >= cover
        line.append((bt, ip, e, ok))
        log(f"  {bt:.2f}   {ip:.3f}   {bt / ip:5.2f}  {e['q0']:.2f}  {e['R_q2']:.3f}    {e['R_ec']:.3f}  {e['Z_ec']:+.3f}   {e['shear']:.2f}    "
              f"{e['n_ch']:2d}                      {e['inner'] * 100:4.1f} / {e['outer'] * 100:4.1f}  {'' if ok else '(coverage short)'}"
              + (f"   | {e['d'] * 100:5.1f}   {e['iec']:5.1f} / {e['ienc']:4.0f}   {e['ds']:+.2f}   {e['dr'] * 100:+.1f}" if base.ec_tor != 0 else ''))

    # error band along the matched line
    for k, (bt, ip, e, ok) in enumerate(line):
        line[k] = (bt, ip, e, ok, error_budget(base, bt, ip, cover, offset, a.frac, err))

    # selected Bt : matched Ip with its error range
    pts = []
    log(f"\nselected Bt, EC {want} ({model}, u = {base.ec_u:g}) with the error range:")
    log('  Bt[T]   Ip[MA]  range [MA]       Bt/Ip   R_q2[m]  R_EC[m] Z_EC[m]  q0    shear  ECE inner/outer [cm]')
    for bt in (a.bt_points if ec_on else []):
        ip = match_ip(base, bt, offset, cover, 0.15, 1.0, a.frac)
        if not np.isfinite(ip):
            log(f'  {bt:.3f}   no match')
            continue
        e = evaluate(base, bt, ip, cover, offset, a.frac)
        bud = error_budget(base, bt, ip, cover, offset, a.frac, err)
        pts.append((bt, ip, e, bud))
        log(f"  {bt:.3f}   {ip:.3f}   {ip - bud['ip_dn']:.3f}-{ip + bud['ip_up']:.3f}   {bt / ip:5.2f}   {e['R_q2']:.3f}    "
              f"{e['R_ec']:.3f}  {e['Z_ec']:+.3f}   {e['q0']:.2f}  {e['shear']:.2f}   {e['inner'] * 100:4.1f} / {e['outer'] * 100:4.1f}")
    if pts:
        names = list(pts[0][3]['items'])
        for title, idx, unit, fac in (('EC position against q=2 [cm] (+ : further inside)', 0, 'cm', 100),
                                      ('matched Ip [kA]', 1, 'kA', 1000)):
            log(f"\nerror budget, change of the {title}:")
            log('  Bt[T] ' + ''.join(f'{n:>19s}' for n in names) + f'{"total":>15s}')
            for bt, ip, e, bud in pts:
                cells = []
                for n in names:
                    v = bud['items'][n][idx] * fac
                    cells.append(f'{np.nanmin(v):+6.1f}/{np.nanmax(v):+5.1f}' if len(v) > 1 else
                                 f'{v[0]:+6.1f}' if len(v) else 'n/a')
                tot = (f"+{bud['d_up'] * fac:.1f}/-{bud['d_dn'] * fac:.1f}" if idx == 0 else
                       f"+{bud['ip_up'] * fac:.1f}/-{bud['ip_dn'] * fac:.1f}")
                log(f'  {bt:.2f} ' + ''.join(f'{c:>19s}' for c in cells) + f'{tot:>15s}')

    # map : the Ip range is widened so that all marked points are inside the figure
    ip_lo, ip_hi = a.ip_range
    if pts:
        ip_lo = min(ip_lo, min(p[1] - p[3]['ip_dn'] for p in pts) - 0.01)
        ip_hi = max(ip_hi, max(p[1] + p[3]['ip_up'] for p in pts) + 0.01)
    bts = np.linspace(a.bt_range[0], a.bt_range[1], 57)
    ips = np.linspace(ip_lo, ip_hi, int(round((ip_hi - ip_lo) / 0.005)) + 1)
    keys = ('d', 'dev', 'R_q2', 'shear', 'n_ch', 'inner', 'outer', 'R_ec', 'lh-pabs', 'lh-q2', 'lh-rho50', 'lh-rho16', 'lh-current')
    M = {k: np.full((len(ips), len(bts)), np.nan) for k in keys}
    for i, ip in enumerate(ips):
        for j, bt in enumerate(bts):
            e = evaluate(base, bt, ip, cover, offset, a.frac)
            for k in keys:
                M[k][i, j] = e[k]

    # without EC : q = 2 and the ECE channels along the operating-point Ip
    qline = [] if ec_on else [(bt, base.ip, evaluate(base, bt, base.ip, cover, offset, a.frac)) for bt in bgrid]
    return dict(line=line, pts=pts, qline=qline, bts=bts, ips=ips, M=M, ip_lo=ip_lo, ip_hi=ip_hi,
                want=want, model=model, cover=cover, pr=pr)


def align_table(fig):
    """Put the table under the map with the same horizontal extent, so that every column
    sits under its Bt value (call after tight_layout)."""
    pair = getattr(fig, '_map_table', None)
    if pair is None:
        return
    ax, tab = pair
    pa, pt = ax.get_position(), tab.get_position()
    top = pt.y1
    try:                         # close the gap : table top just under the x-axis label of the map
        bb = ax.get_tightbbox(fig.canvas.get_renderer()).transformed(fig.transFigure.inverted())
        top = bb.y0 - 0.006
    except Exception:
        pass
    tab.set_position([pa.x0, pt.y0, pa.width, max(top - pt.y0, pt.height)])


def draw(res, a, base, fig, fig_ece=None, mark=None, short=False):
    """Draw the results of compute() : the map (with the table) on fig, and the ECE distribution
    along the matched line on fig_ece (or, if fig_ece is None, as the right panel of fig).
    mark = (Bt, Ip) adds a marker on the map; short = one-line title (GUI). Returns fig."""
    line, pts, qline, bts, ips, M = (res[k] for k in ('line', 'pts', 'qline', 'bts', 'ips', 'M'))
    ip_lo, ip_hi, want, model, cover, pr = (res[k] for k in ('ip_lo', 'ip_hi', 'want', 'model', 'cover', 'pr'))
    fig.clear()
    if fig_ece is None:
        gs = fig.add_gridspec(2, 2, height_ratios=[5.2, 1.05])
        axs = [fig.add_subplot(gs[0, 0]), fig.add_subplot(gs[0, 1])]
    else:
        fig_ece.clear()
        gs = fig.add_gridspec(2, 1, height_ratios=[5.2, 1.05])
        axs = [fig.add_subplot(gs[0, 0]), fig_ece.add_subplot(111)]
    ax = axs[0]
    lev = np.arange(-12, 12.1, 2)
    key, clab, scale, cmap = COLOR_MAPS[a.color]
    if a.color == 'ec':
        cf = ax.contourf(bts, ips, M['d'] * 100, levels=lev, cmap=cmap, extend='both')
    else:
        z = M[key] * scale
        zmin, zmax = (np.nanmin(z), np.nanmax(z)) if np.isfinite(z).any() else (0.0, 1.0)
        clev = matplotlib.ticker.MaxNLocator(12).tick_values(zmin, zmax if zmax > zmin else zmin + 1)
        if np.isnan(z).any():                 # no deposition in the model : grey background shows through
            ax.set_facecolor('0.85')
            ax.fill_between([], [], [], color='0.85', label='no LH absorption (model)')
        cf = ax.contourf(bts, ips, z, levels=clev, cmap=cmap, zorder=1)
    fig.colorbar(cf, ax=ax, label=clab)
    # ax.contour(bts, ips, M['dev'] * 100, levels=[-a.tol, a.tol], colors='k', linewidths=0.8, linestyles='--')
    halo = [pe.withStroke(linewidth=4, foreground='w')]
    if np.isfinite(M['dev']).any():
        cl = ax.contour(bts, ips, M['dev'] * 100, levels=[0.0], colors='k', linewidths=2, zorder=6)
        # matplotlib >= 3.8 : the contour set is one artist ; older versions : one collection per level
        for art in ([cl] if hasattr(cl, 'set_path_effects') else cl.collections):
            art.set_path_effects(halo)
    if a.inside != 0 and np.isfinite(M['dev']).any():
        ax.contour(bts, ips, M['dev'] * 100, levels=[a.inside], colors='k', linewidths=1.0)
    cs = ax.contour(bts, ips, M['shear'], levels=[0.4, 0.6, 0.8, 1.0, 1.2, 1.5],
                    colors='g' if a.color == 'ec' else 'w', linewidths=0.8)
    ax.clabel(cs, fmt='s=%.1f', fontsize=7)
    k0 = pr['bt'] / pr['ip']
    ax.plot(bts, bts / k0, color='yellow', lw=4, solid_capstyle='butt', zorder=4)      # same Bt/Ip as the shot
    ax.plot(bts, bts / k0, color='k', lw=1.8, ls=(0, (6, 3)), zorder=5)
    # label on the part of the Bt/Ip line that is inside the plot, rotated with the line
    vis = bts[(bts / k0 >= ip_lo) & (bts / k0 <= ip_hi)]
    if len(vis):
        # position along the line with the fewest marked points next to the label (axes-normalised distances);
        # the label goes below the line in the upper half of the plot so that it stays inside the axes
        xn = lambda x: (x - bts[0]) / (bts[-1] - bts[0])
        yn = lambda y: (y - ip_lo) / (ip_hi - ip_lo)
        below = yn((vis[0] + vis[-1]) / 2 / k0) > 0.5
        best = None
        for f in np.linspace(0.15, 0.85, 29):
            x = vis[0] + f * (vis[-1] - vis[0])
            # label occupies 0.04..0.12 (axes units) above (or below) the line ; a point counts with its error bar
            near = 0
            for p_ in pts:
                y0 = yn(p_[0] / k0)
                lo_, hi_ = sorted((y0 + 0.02, y0 + 0.14) if not below else (y0 - 0.14, y0 - 0.02))
                plo, phi = yn(p_[1] - p_[3]['ip_dn']), yn(p_[1] + p_[3]['ip_up'])
                near += (abs(xn(p_[0]) - xn(x)) < 0.27) and (phi > lo_) and (plo < hi_)
            score = (near, abs(f - 0.55))
            if best is None or score < best[0]:
                best = (score, x)
        xl = best[1]
        ax.annotate(f'Bt/Ip = {k0:.2f} (same as #{a.shot})', (xl, xl / k0), xytext=(0, -4 if below else 4),
                    textcoords='offset points', color='k', fontsize=8, fontweight='bold', ha='center',
                    va='top' if below else 'bottom', zorder=6,
                    rotation=np.degrees(np.arctan(1 / k0)), rotation_mode='anchor', transform_rotates_text=True,
                    bbox=dict(facecolor='w', edgecolor='none', alpha=0.8, pad=1))
    # error band along the matched line and the selected Bt with error bars
    if line:
        lb = np.array([l[0] for l in line])
        lip = np.array([l[1] for l in line])
        lup = np.array([l[4]['ip_up'] for l in line])
        ldn = np.array([l[4]['ip_dn'] for l in line])
        band = 'k' if a.color == 'ec' else 'w'
        ax.fill_between(lb, lip - ldn, lip + lup, facecolor=band, alpha=0.18 if band == 'k' else 0.3, edgecolor='none', zorder=3)
        ax.plot(lb, lip - ldn, '--', color=band, lw=0.8, zorder=3)
        ax.plot(lb, lip + lup, '--', color=band, lw=0.8, zorder=3)
    if pts:
        ax.errorbar([p_[0] for p_ in pts], [p_[1] for p_ in pts],
                    yerr=[[p_[3]['ip_dn'] for p_ in pts], [p_[3]['ip_up'] for p_ in pts]],
                    fmt='o', ms=6, mfc='w', mec='k', mew=1.5, ecolor='k', elinewidth=1.5, capsize=4,
                    zorder=7, clip_on=False)
        if a.color != 'ec':
            for art in ax.containers[-1].lines[1:]:
                for x in (art if isinstance(art, tuple) else [art]):
                    x.set_path_effects([pe.withStroke(linewidth=3.5, foreground='w')])
    if line:
        ax.plot([], [], 'k-', lw=2, label=f'EC {want} ({model})')
        ax.fill_between([], [], [], facecolor='0.6', alpha=0.5,
                        label='error range (angles, position, ' + ('refraction' if (not base.ec_refract) else 'ne profile') + ', Doppler, q model)')
    if pts:
        ax.errorbar([], [], yerr=[], fmt='o', ms=6, mfc='w', mec='k', mew=1.5, ecolor='k', capsize=4,
                    label='selected Bt (values in the table)')
    if a.inside != 0:
        ax.plot([], [], 'k-', lw=1.0, label=f'EC {a.inside:g} cm further inside')
    if mark is not None:
        ax.plot(*mark, marker='P', ms=11, mfc='tab:red', mec='w', mew=1.2, ls='none', zorder=8,
                label=f'Bt {mark[0]:.2f} T, Ip {mark[1]:.3f} MA (profiles tab)')
    if ax.get_legend_handles_labels()[0]:
        ax.legend(fontsize=7, loc='upper left', framealpha=0.9)
    ax.set_xlabel('Bt [T]')
    ax.set_ylabel('Ip [MA]')
    ax.set_ylim(ip_lo, ip_hi)
    ax.set_xlim(bts[0], bts[-1])
    if short:
        wtxt = 'on q=2' if (a.frac is None and a.offset == 0) else want
        ax.set_title((f'EC {wtxt} ({model}),  toroidal {base.ec_tor:g} / poloidal {base.ec_pol:g} deg'
                      if base.pec > 0 else 'EC off') + f'   |   #{a.shot} {a.time:g} s', fontsize=9)
    else:
        ax.set_title(f'#{a.shot} t={a.time:g}s q profile scaled as Bt/Ip\n'
                 + (f'thick line : EC {want} ({model}), {base.fec:g} GHz, toroidal {base.ec_tor:g} / poloidal {base.ec_pol:g} deg\n'
                    if base.pec > 0 else 'EC off (P_EC = 0)\n')
                 + ('' if a.color == 'ec' else
                    f'colour : {clab} (heuristic LH model)\n'
                    f'LH FAM {base.plh1:.2f} / PAM {base.plh2:.2f} MW, n|| {base.npar1:g} / {base.npar2:g}, nbar {base.nbar:.2f}e19, Te0 {base.te0:.2f} keV\n')
                 + f"{'green' if a.color == 'ec' else 'white'} : shear at q=2, yellow/black dashed : Bt/Ip of the shot",
                 fontsize=9)

    fig._map_table = None
    if pts:
        tab = fig.add_subplot(gs[1, 0])
        tab.axis('off')
        rows = [('Ip [MA]', lambda p_: f'{p_[1]:.3f}', 'bold'),
                ('Ip low [MA]', lambda p_: f"{p_[1] - p_[3]['ip_dn']:.3f}", 'normal'),
                ('Ip high [MA]', lambda p_: f"{p_[1] + p_[3]['ip_up']:.3f}", 'normal'),
                ('shear at q=2', lambda p_: f"{p_[2]['shear']:.2f}", 'normal')]
        n = len(rows)
        tab.set_xlim(bts[0], bts[-1])
        tab.set_ylim(0, n + 1)
        xb = np.array([p_[0] for p_ in pts])
        half = 0.5 * (np.min(np.diff(np.sort(xb))) if len(xb) > 1 else 0.05)
        x0, x1 = xb.min() - half, xb.max() + half          # edges of the first and last column
        # row labels just left of the first column when there is room, else left of the axes
        room = (x0 - bts[0]) / (bts[-1] - bts[0]) > 0.14
        xl = x0 if room else bts[0]
        tab.fill_between([xl if room else bts[0], x1], n, n + 1, color='0.92', zorder=0, clip_on=False)
        for y in range(n + 1):
            tab.plot([xl if room else bts[0], x1], [y, y], color='0.75', lw=0.6, clip_on=False)
        for xc in np.concatenate(([x0], 0.5 * (np.sort(xb)[1:] + np.sort(xb)[:-1]), [x1])):
            tab.plot([xc, xc], [0, n + 1], color='0.85', lw=0.6, clip_on=False)
        fs = 8 if len(pts) <= 6 else 7
        for p_ in pts:
            tab.text(p_[0], n + 0.5, f'{p_[0]:.2f} T', ha='center', va='center', fontsize=fs, fontweight='bold')
            for r, (lab, fmt, wt) in enumerate(rows):
                tab.text(p_[0], n - r - 0.5, fmt(p_), ha='center', va='center', fontsize=fs, fontweight=wt)
        for r, (lab, fmt, wt) in enumerate(rows):
            tab.annotate(lab, (xl, n - r - 0.5), xytext=(-6, 0),
                         textcoords='offset points', ha='right', va='center', fontsize=fs, fontweight=wt)
        fig._map_table = (ax, tab)

    ax = axs[1]
    if line:
        b = np.array([l[0] for l in line])
        ax.plot(b, [l[2]['R_q2'] for l in line], 'k-', lw=2, label='q=2 (HFS)')
        ax.plot(b, [l[2]['R_ec_mid'] for l in line], 'r--', lw=1.5, label='EC flux surface (HFS mid-plane)')
        rm = np.array([l[2]['R_ec_mid'] for l in line])
        ax.fill_between(b, rm - np.array([l[4]['d_dn'] for l in line]), rm + np.array([l[4]['d_up'] for l in line]),
                        color='r', alpha=0.15, label='EC error range (+ : inside q=2)')
        if any(abs(l[2]['Z_ec']) > 0.01 or l[2]['side'] == 'LFS' for l in line):
            ax.plot(b, [l[2]['R_ec'] for l in line], 'r:', lw=1.2, label='EC absorption R (off mid-plane / LFS)')
            for l in line[::2]:
                ax.annotate(f"Z={l[2]['Z_ec'] * 100:+.0f}", (l[0], l[2]['R_ec']), xytext=(0, 4),
                            textcoords='offset points', fontsize=6, color='r', ha='center')
        ok = np.isfinite(pr['ece_te'])
        for k, (c, r) in enumerate(zip(pr['ece_ch'][ok], pr['ece_R'][ok])):
            ax.plot(b, r * b / pr['bt'], color='tab:blue', lw=0.6)
            ax.text(b[-1] + 0.004, r * b[-1] / pr['bt'], f'{int(c)}', color='tab:blue', fontsize=6, va='center')
        ax.fill_between(b, np.array([l[2]['R_q2'] for l in line]) - cover, np.array([l[2]['R_q2'] for l in line]) + cover,
                        color='k', alpha=0.08, label=f'q=2 $\\pm$ {a.cover:g} cm')
        ax.plot([], [], color='tab:blue', lw=0.6, label='ECE channels')
        ax.axhline(base.raxis, color='gray', lw=0.6)
        ax2 = ax.twiny()
        ax2.set_xlim(ax.get_xlim())
        tick = b[::2]
        ax2.set_xticks(tick)
        ax2.set_xticklabels(['%.3f' % l[1] for l in line[::2]], fontsize=7)
        ax2.set_xlabel('matched Ip [MA]', fontsize=8)
        ax.legend(fontsize=7, loc='lower right')
        ax.set_title('along the matched line', fontsize=9, y=1.12)
    elif qline:
        b = np.array([l[0] for l in qline])
        rq = np.array([l[2]['R_q2'] for l in qline])
        ax.plot(b, rq, 'k-', lw=2, label='q=2 (HFS)')
        ax.fill_between(b, rq - cover, rq + cover, color='k', alpha=0.08, label=f'q=2 $\\pm$ {a.cover:g} cm')
        ok = np.isfinite(pr['ece_te'])
        for c, r in zip(pr['ece_ch'][ok], pr['ece_R'][ok]):
            ax.plot(b, r * b / pr['bt'], color='tab:blue', lw=0.6)
            ax.text(b[-1] + 0.004, r * b[-1] / pr['bt'], f'{int(c)}', color='tab:blue', fontsize=6, va='center')
        ax.plot([], [], color='tab:blue', lw=0.6, label='ECE channels')
        ax.axhline(base.raxis, color='gray', lw=0.6)
        ax.legend(fontsize=7, loc='lower right')
        ax.set_title(f'EC off: q=2 and ECE channels at Ip = {base.ip:.3f} MA', fontsize=9)
    ax.set_xlabel('Bt [T]')
    ax.set_ylabel('R [m]  (mid-plane)')
    fig.tight_layout()
    align_table(fig)
    if fig_ece is not None:
        fig_ece.tight_layout()
    return fig


def run(a, base, fig, log=print, changed=(), mark=None, fig_ece=None, short=False):
    """compute() and draw() in one call (command line)."""
    return draw(compute(a, base, log, changed), a, base, fig, fig_ece, mark, short)


def main():
    ap, pnames = build_parser()
    a = ap.parse_args()
    over = {k: getattr(a, k) for k in pnames if hasattr(a, k)}
    if not a.show:
        matplotlib.use('Agg')
    import matplotlib.pyplot as plt

    base = w.load_shot(a.shot, a.time, a.dt)
    base = replace(base, ec_tor=a.ec_tor, ec_pol=a.ec_pol, fec=a.fec, pec=a.pec, ec_refract=0 if a.straight else 1, **over)
    fig = run(a, base, plt.figure(figsize=(13, 6.8)), changed=list(over))
    out = a.out or os.path.join(os.path.dirname(os.path.abspath(__file__)), 'figs', 'eitb', f'west_bt_ip_map_{a.shot}.png')
    fig.savefig(out, dpi=110)
    print('saved', out)
    if a.show:
        plt.show()


if __name__ == '__main__':
    main()
