#!/usr/bin/env python
"""
Rough (0-D / 1-D analytic) estimate of where LHCD, ECRH/ECCD and ICRH deposit
in WEST, and how the location moves with Bt, Ip and density.

This is NOT a ray-tracing / Fokker-Planck code. It only uses
  EC  : cold resonance + Doppler/relativistic shift along a cold O-mode ray
        (refraction, default) or a straight beam (--ec-refract 0)
  IC  : cyclotron resonance layer + Doppler width
  LH  : accessibility (with a margin, for a launched spectrum of width lh_sigma),
        toroidal n|| upshift bound and the ELD condition ("propagation domain"
        picture); first-pass ELD absorption + multi-pass rest with dP/dV ~ ne Te
        (heuristic, calibrated with WEST 2026 #66013-66028)
on analytic profiles (ne, Te parabolic-like; q from j ~ (1-rho^2)^nu).

Usage examples
  python west_hcd_location.py                         # default case + scans
  python west_hcd_location.py --bt 3.5 --ip 0.4 --nbar 3.5 --te0 3.0
  python west_hcd_location.py --ec-tor 20 --ec-pol 8  # ECCD steering
  python west_hcd_location.py --fic 53 --npar 1.7 --show
  python west_hcd_location.py --shot 63702 --time 8   # measured q, Te, Bt, Ip, ne
  python west_hcd_location.py --shot 63702 --time 8 --bt 3.5 --ip 0.47
                                    # shot profiles, q rescaled as Bt/Ip

With --shot the EQ (NICE) q profile, R_axis, a, kappa, the SECE Te profile
(fit of te0 and alpha_t, channels on the HFS of the axis), Bt, Ip, ne, P_LH and N_LH
are read around --time with fluctana's westdata (hdf5 file, or IMAS on altair; see west_io.py). There is
no ne profile in the file: the analytic shape is kept and scaled to 'ne'.
Options given explicitly on the command line override the shot values; if Bt
or Ip is changed (also in the scans) the measured q is scaled as Bt/Ip.

Hardware numbers (WEST User Portal pages + "WEST machine capabilities for 2025")
  LH   : LH1 = FAM, n||0 = 2.0 +-0.3, 4 MW ; LH2 = PAM, n||0 = 1.7 +-0.3, 3 MW
         (--plh1/--npar1, --plh2/--npar2 ; with --shot P_LH1, P_LH2, N_LH1, N_LH2 are read)
  ICRH : 48, 53, 55.5, 57, 63 MHz (+-2), generators 46-65 MHz ; two straps
         225 mm centre to centre -> dipole k|| = pi/0.225 = 14 /m ;
         per antenna 3 MW/30 s, 2 MW/60 s, 1 MW/1000 s (one antenna in 2026)
  EC   : injection angles within +-25 deg (toroidal and poloidal),
         < 1 MW per gyrotron (one gyrotron in 2026)
  machine : Bt <= 3.7 T, Ip <= 1 MA, R/a = 2.5/0.5, elongation <= 1.35
EC details from Delpech et al., FED 186 (2023) 113360 and IEEE TPS 54 (2026) 5466
  gyrotron TH1511 : TE20,8 at 104.92 GHz (design) ; ~0.2 GHz shift during the
         first ~100 ms (cavity thermal expansion, +-0.5 cm in R) ; a competing
         TE21,8 mode at 107.5 GHz lasts <= 4 ms at every turn-on and is seen
         on ECE ; HV rise 10 ms, modulation of the HVPS not foreseen (~5 ms)
  power : 1 MW / 5 s at the window (test stand), repetitive pulses 0.8 MW ;
         on WEST in 2025 only 0.3-0.5 MW, < 100 ms ; next step 1 MW / 10 s
  launcher : old Tore Supra equatorial launcher, three steerable mirrors
         (upper / equatorial / lower) ; gyrotron 1 is on the EQUATORIAL line
         -> ec_zl = 0 ; first plasma shots at (tor, pol) = (0, 0) deg, O1,
         Bt = 3.7 T. Per line : 1 MW / 10 s, 0.8 MW / 30 s, 0.7 MW / 500 s
         (1000 cycles, mirror M1 temperature). In-vessel calibration error
         +-0.4 deg toroidal, +-0.6 deg poloidal ; hysteresis of a few deg, so
         the mirrors are set before the shot (no real-time steering).
  polarisation : two polarisers, set with ECPOL for the angles and field
         configuration ; an oblique (ECCD) setting has not been used yet.
  NOT in those documents (still assumed here): EC mirror R (ec_rl), heights
  of the upper / lower mirrors, LH grill radius, ICRH phasing (dipole) and
  minority tail energy.

Conventions
  Bt   : vacuum toroidal field [T] at R0 = 2.5 m
  Ip   : [MA],  nbar : central-chord line-averaged density [1e19 m^-3]
  rho  : normalised minor radius (circular-like, elongation only via Z/kappa)
"""
import argparse
import os
from dataclasses import dataclass, replace

import numpy as np
import matplotlib

E = 1.602176634e-19
ME = 9.1093837e-31
MP = 1.67262192e-27
C = 2.99792458e8
EPS0 = 8.8541878e-12
MU0 = 4e-7 * np.pi
MEC2_KEV = 510.999

R0 = 2.5  # [m] reference radius for Bt
BT_MAX, IP_MAX = 3.7, 1.0                    # nominal machine limits
IC_FREQS = (48.0, 53.0, 55.5, 57.0, 63.0)    # nominal ICRH frequencies [MHz], +-2
IC_FRANGE = (46.0, 65.0)                     # generator range [MHz]
EC_ANGLE_MAX = 25.0                          # [deg]
EC_ANGLE_ERR = (0.4, 0.6)                    # [deg] calibration error, toroidal / poloidal (Delpech 2026)
EC_LINE_LIMIT = ((0.6, 1000.0), (0.7, 500.0), (0.8, 30.0), (0.9, 20.0), (1.0, 10.0))
                                             # (P [MW], pulse [s]) per launcher line, 1000 cycles (Delpech 2023 Fig. 5)
LH_LIMITS = (('LH1/FAM', 'npar1', 'plh1', 2.0, 4.0), ('LH2/PAM', 'npar2', 'plh2', 1.7, 3.0))


def hardware_warnings(p):
    """List of strings: settings outside the documented WEST capabilities."""
    w = []
    if p.bt > BT_MAX + 0.1:   # shot files give 3.76 T at R = 2.5 m for "3.7 T" operation
        w.append(f'Bt {p.bt:.2f} T > machine maximum (nominal {BT_MAX} T, 3.76 T in the shot files)')
    if p.ip > IP_MAX:
        w.append(f'Ip {p.ip:.2f} MA > machine maximum {IP_MAX} MA')
    if max(abs(p.ec_pol), abs(p.ec_tor)) > EC_ANGLE_MAX:
        w.append(f'EC injection angle beyond +-{EC_ANGLE_MAX:g} deg')
    if p.pec > 1.0:
        w.append(f'P_EC {p.pec:.1f} MW > 1 MW (one gyrotron)')
    elif p.pec >= EC_LINE_LIMIT[0][0]:
        tmax = float(np.exp(np.interp(p.pec, *zip(*[(P, np.log(t)) for P, t in EC_LINE_LIMIT]))))
        if p.ec_len > tmax:
            w.append(f'EC {p.pec:.2f} MW for {p.ec_len:g} s > launcher line limit ~{tmax:.0f} s '
                     '(1000 cycles, Delpech 2023)')
    if not IC_FRANGE[0] <= p.fic <= IC_FRANGE[1]:
        w.append(f'ICRH {p.fic:g} MHz outside the generator range {IC_FRANGE[0]:g}-{IC_FRANGE[1]:g} MHz')
    elif min(abs(p.fic - f) for f in IC_FREQS) > 2.0:
        w.append(f'ICRH {p.fic:g} MHz is not within +-2 MHz of a nominal frequency {IC_FREQS}')
    if p.pic > 3.0:
        w.append(f'P_IC {p.pic:.1f} MW > 3 MW (one antenna, 30 s)')
    for name, kn, kp, n0, pmax in LH_LIMITS:
        if abs(getattr(p, kn) - n0) > 0.3 + 1e-6:
            w.append(f'{name} n|| {getattr(p, kn):.2f} outside {n0:g} +- 0.3')
        if getattr(p, kp) > pmax + 1e-6:
            w.append(f'{name} power {getattr(p, kp):.1f} MW > {pmax:g} MW')
    return w


def ec_notes(p):
    """List of strings: EC settings not yet used on WEST plasmas (Delpech 2026)."""
    n = []
    if p.ec_tor != 0 or p.ec_pol != 0:
        n.append(f'EC angles (tor {p.ec_tor:g}, pol {p.ec_pol:g} deg): only (0, 0) used on plasma so far; '
                 'the polariser setting must be recomputed (ECPOL) for these angles')
    if p.pec > 0.5:
        n.append(f'P_EC {p.pec:.2f} MW: 2025 plasma operation was 0.3-0.5 MW, < 100 ms')
    if abs(p.ec_zl) > 1e-6:
        n.append(f'ec_zl = {p.ec_zl:+.2f} m: gyrotron 1 is on the equatorial line (Z ~ 0)')
    return n


@dataclass
class Params:
    # ---- plasma
    bt: float = 3.5        # [T] at R0
    ip: float = 0.4        # [MA]
    nbar: float = 3.5      # [1e19 m^-3] line averaged
    te0: float = 3.0       # [keV]
    q0: float = 1.2        # axis q (sets current peaking)
    raxis: float = 2.52    # [m]
    a: float = 0.45        # [m]
    kappa: float = 1.3
    alpha_n: float = 0.5   # ne ~ (1-rho^2)^alpha_n
    alpha_t: float = 1.5   # Te ~ (1-rho^2)^alpha_t
    ne_edge_frac: float = 0.3
    te_edge: float = 0.05  # [keV]
    # ---- ECRH / ECCD (TH1511, O1, equatorial launcher line ; Delpech 2023, 2026)
    fec: float = 104.9     # [GHz] TE20,8 (design 104.92)
    ec_harm: int = 1
    ec_rl: float = 3.5     # [m] last mirror R (ASSUMED, not in the papers)
    ec_zl: float = 0.0     # [m] last mirror Z (equatorial steering mirror)
    ec_pol: float = 0.0    # [deg] poloidal angle (+ = upward)
    ec_tor: float = 0.0    # [deg] toroidal angle (0 = pure heating)
    ec_u: float = 2.5      # resonant v|| / v_te where the beam is absorbed
    pec: float = 0.7       # [MW] in the plasma (1 MW at the gyrotron window)
    ec_len: float = 3.0    # [s] EC pulse length (only checked against the launcher limit)
    ec_zeta0: float = 0.35 # ECCD dimensionless efficiency w/o trapping
    ec_refract: int = 1    # 1 : cold O-mode ray tracing (refraction) ; 0 : straight beam
    # ---- LHCD (3.7 GHz)
    flh: float = 3.7       # [GHz]
    npar1: float = 2.0     # LH1 (FAM) launched n||, adjustable 2.0 +- 0.3
    npar2: float = 1.7     # LH2 (PAM) launched n||, adjustable 1.7 +- 0.3
    plh1: float = 2.0      # [MW] LH1 (FAM), max 4
    plh2: float = 2.0      # [MW] LH2 (PAM), max 3
    lh_rant: float = 2.99  # [m] grill mouth
    lh_celd: float = 6.5   # ELD: n|| >= celd / sqrt(Te[keV])
    lh_cap: float = 10.0   # cap of the n|| upshift
    lh_lambda: float = 0.2 # first-pass absorption length in rho (where the upshift reaches ELD)
    lh_sigma: float = 0.04 # Gaussian width of the launched n|| spectrum (effective; 0 = one n||)
    lh_dacc: float = 0.14  # accessibility margin: needs n|| >= n_acc + lh_dacc on the way to the axis
    lh_eta: float = 0.7    # [1e19 A/W/m^2]  I = eta P / (nbar R)
    # ---- ICRH (H minority in D)
    fic: float = 55.5      # [MHz]
    ic_harm: int = 1       # harmonic of the H cyclotron frequency
    ic_kpar: float = 14.0  # [1/m] pi/0.225 m strap spacing, dipole phasing
    pic: float = 1.0       # [MW] one antenna: 1 (1000 s), 2 (60 s), 3 (30 s)
    ic_tmin: float = 10.0  # [keV] minority tail energy  (ASSUMED)
    amain: float = 2.0     # main ion mass number
    q_meas: int = 1        # 1 : measured q of the shot (scaled as Bt/Ip) ; 0 : analytic q from q0
    # ---- measured profiles (set by load_shot, not a command line option)
    prof: object = None    # dict(rho, q, bt, ip, shot, time, ...)


# --------------------------------------------------------------- profiles
def _shape(rho, alpha):
    return np.clip(1.0 - np.clip(rho, 0, 1) ** 2, 0, None) ** alpha


def ne_profile(p, rho):
    """ne [m^-3]; ne0 chosen so that the central-chord average equals nbar."""
    x = np.linspace(0, 1, 401)
    f = p.ne_edge_frac
    mean = np.trapz(f + (1 - f) * _shape(x, p.alpha_n), x)
    ne0 = p.nbar * 1e19 / mean
    return ne0 * (f + (1 - f) * _shape(rho, p.alpha_n))


def te_profile(p, rho):
    """Te [keV]"""
    return p.te_edge + (p.te0 - p.te_edge) * _shape(rho, p.alpha_t)


def b_tor(p, R):
    return p.bt * R0 / R


def q_profile(p, rho):
    """q(rho), Btheta(rho) [T] for j ~ (1-rho^2)^nu with nu from q0."""
    rho = np.maximum(np.asarray(rho, float), 1e-4)
    kfac = (1 + p.kappa ** 2) / 2
    b0 = b_tor(p, p.raxis)
    if p.prof is not None and p.q_meas:  # measured q, scaled as Bt/Ip
        pr = p.prof
        q = np.interp(rho, pr['rho'], pr['q']) * (p.bt / pr['bt']) * (pr['ip'] / p.ip)
        bth = rho * p.a * b0 * np.sqrt(kfac) / (p.raxis * q)
        return q, bth
    qa = 2 * np.pi * p.a ** 2 * b0 * kfac / (MU0 * p.raxis * p.ip * 1e6)
    nu = max(qa / p.q0 - 1.0, 0.0)
    frac = 1 - (1 - np.clip(rho, 0, 1) ** 2) ** (nu + 1)
    q = qa * rho ** 2 / frac
    bth = MU0 * p.ip * 1e6 * frac / (2 * np.pi * rho * p.a * np.sqrt(kfac))
    return q, bth


def q_surface(p, qv):
    """rho of the outermost q = qv crossing (nan if none)."""
    rho = np.linspace(1e-3, 1, 1000)
    q, _ = q_profile(p, rho)
    d = q - qv
    idx = np.where(d[:-1] * d[1:] <= 0)[0]
    if len(idx) == 0:
        return np.nan
    i = idx[-1]
    return float(rho[i] + (rho[i + 1] - rho[i]) * (0 - d[i]) / (d[i + 1] - d[i] + 1e-30))


def rho_of(p, R, Z=0.0):
    return np.hypot(R - p.raxis, Z / p.kappa) / p.a


# --------------------------------------------------------------- shot data
def load_shot(shot, time, dt=0.25, base=None):
    """Params with measured Bt, Ip, ne, P_LH, geometry, q profile and a Te fit.
    Data through west_io.py (fluctana westdata : hdf5 file, or IMAS on altair).
    Raises ValueError if there is no equilibrium near the time or Bt, Ip, R_axis or a are missing
    (e.g. a time after the end of the shot); a missing ne keeps the base value (with a note)."""
    from scipy.optimize import least_squares
    import west_io as wio
    if not dt > 0:
        raise ValueError(f'dt must be > 0 (got {dt:g})')
    p = Params() if base is None else base
    win = (time - dt, time + dt)

    eqd = wio.equilibrium(shot, occ=1)
    if eqd is None:
        raise FileNotFoundError(f'no equilibrium for shot {shot} (hdf5 EQ group or IMAS)')
    occ = eqd['occ']
    eq = f'EQ_{occ}'
    T = eqd['TIME']
    m = (T >= win[0]) & (T <= win[1])
    if not m.any():                    # no equilibrium time in the window : the nearest, if close
        it = int(np.argmin(np.abs(T - time)))
        if abs(T[it] - time) > dt + 0.1:
            raise ValueError(f'#{shot}: no equilibrium near t = {time:g} s '
                             f'(EQ times {T[0]:.2f}-{T[-1]:.2f} s)')
        m = np.zeros(len(T), bool)
        m[it] = True
    q = np.nanmean(eqd['Q'][m], axis=0)
    rin = np.nanmean(eqd['R_IN'][m], axis=0)
    rout = np.nanmean(eqd['R_OUT'][m], axis=0)
    half = (rout - rin) / 2
    a = float(half[-1])

    def eq_mean(cname):          # equilibrium scalar on the same time points as the profiles
        sig = wio.signal(shot, cname, tree=occ)
        if sig is None:
            return np.nan
        return float(np.nanmean(np.interp(T[m], sig[0], sig[1])))
    raxis, kappa = eq_mean('R_axis'), eq_mean('kappa')
    bt, ip = abs(wio.mean(shot, 'Bt', win)), abs(wio.mean(shot, 'Ip', win)) / 1e6
    nbar = wio.mean(shot, 'ne', win) / 1e19
    missing = [n for n, v in (('Bt', bt), ('Ip', ip), ('R_axis', raxis), ('a', a)) if not np.isfinite(v) or v <= 0]
    if missing:
        raise ValueError(f"#{shot} at t = {time:g} s: no {', '.join(missing)} (outside the shot?)")
    lh = wio.channels(shot, ['P_LH1-2'], win)
    plh = {c: max(np.nan_to_num(float(np.nanmean(v))), 0) / 1e6 for c, v in zip(lh['clist'], lh['data'])} if lh else {}
    plh1, plh2 = plh.get('P_LH1', 0.0), plh.get('P_LH2', 0.0)
    plh = plh1 + plh2
    # launched n|| (peak) of each launcher : 0 while the launcher is off, with single-sample spikes
    # -> median of the values > 1 ; not set if the launcher was off in the window
    nl = wio.channels(shot, ['N_LH1-2'], win)
    npar_meas = {}
    if nl is not None:
        for c, v in zip(nl['clist'], nl['data']):
            v = v[np.isfinite(v) & (v > 1.0)]
            if len(v) >= 10:
                npar_meas['npar' + c[-1]] = round(float(np.median(v)), 2)
    # EC and IC power of the shot, when westdata has them (IMAS; not in the hdf5 files made so far)
    ec = wio.channels(shot, ['P_ECH'], win)
    pec_meas = max(float(np.nanmean(ec['data'][0])), 0) / 1e6 if ec is not None else None
    ic = wio.channels(shot, ['P_ICH1-3'], win)
    pic_meas = max(float(np.nansum(np.nanmean(ic['data'], axis=1))), 0) / 1e6 if ic is not None else None
    # ECE (SECE01-16): position of every channel is kept, Te = nan if no valid data
    ch, R_all, te_all = [], [], []
    ece = wio.channels(shot, ['SECE01-16'], win)
    if ece is not None:
        for c, r, v in zip(ece['clist'], ece['rpos'], ece['data']):
            v = float(np.nanmean(v)) if np.isfinite(v).any() else np.nan
            ch.append(int(c[4:]))
            R_all.append(float(r))
            te_all.append(v / 1e3 if np.isfinite(v) and v > 50 else np.nan)
    ch, R_all, te_all = np.array(ch), np.array(R_all), np.array(te_all)
    # Te fit : HFS of the axis only (LFS can be non-thermal with LH)
    used = np.isfinite(te_all) & (R_all <= raxis + 0.02) & (R_all > raxis - a)
    R, te = R_all[used], te_all[used]
    kw = dict(bt=bt, ip=ip, nbar=nbar, raxis=raxis, a=a, kappa=kappa,
              q0=float(q[0]))
    for k in ('nbar', 'kappa', 'q0'):          # not measured at this time : keep the base value
        if not np.isfinite(kw[k]) or kw[k] <= 0:
            print(f'  [load_shot] no {k} at this time: default {getattr(p, k):g} kept')
            del kw[k]
    if plh > 0.05:
        kw.update(plh1=plh1, plh2=plh2)
    else:
        print('  [load_shot] no LH power at this time: default plh1, plh2 kept')
    kw.update(npar_meas)
    for k in ('npar1', 'npar2'):
        if k not in npar_meas:
            print(f'  [load_shot] no N_LH{k[-1]} at this time (launcher off or no data): {k} {getattr(p, k):g} kept')
    rho_ch = np.abs(R - raxis) / a
    if len(R) >= 3:
        def resid(x):
            return p.te_edge + (x[0] - p.te_edge) * _shape(rho_ch, x[1]) - te
        fit = least_squares(resid, [float(np.clip(te.max(), 0.11, 19.9)), 1.5], bounds=([0.1, 0.3], [20, 5]))
        kw.update(te0=float(fit.x[0]), alpha_t=float(fit.x[1]))
    else:
        print('  [load_shot] fewer than 3 valid HFS ECE channels: Te0 not changed')
    # values that come from the shot (the other parameters are planning inputs); P_LH1/2 measured even if
    # the defaults were kept, P_EC / P_IC only if westdata could read them
    shot_values = {k: v for k, v in kw.items()}       # incl. npar1/2 when N_LH was read
    if lh is not None:
        shot_values.update(plh1=plh1, plh2=plh2)
    if pec_meas is not None:
        shot_values['pec'] = pec_meas
    if pic_meas is not None:
        shot_values['pic'] = pic_meas
    kw['prof'] = dict(rho=half / a, q=q, bt=bt, ip=ip, shot=shot, time=time, eq=eq, shot_values=shot_values,
                      rho_ch=rho_ch, te_ch=te, R_ch=R, plh_meas=(plh1, plh2),
                      npar_meas=(npar_meas.get('npar1', np.nan), npar_meas.get('npar2', np.nan)),
                      ece_ch=ch, ece_R=R_all, ece_te=te_all, ece_used=used)
    return replace(p, **kw)


# --------------------------------------------------------------- EC
def ec_location(p, u=None):
    """Absorption point of the EC beam (straight line, no refraction).

    Resonance:  n*Omega_ce/omega = gamma - N|| u||,  u|| = u * v_te / c
    Returns dict(R, Z, rho, Rcold, npar, side, miss).
    """
    u = p.ec_u if u is None else u
    if p.pec <= 0:                       # gyrotron off : no absorption point
        return dict(Rcold=np.nan, miss=True, off=True, R=np.nan, Z=np.nan, rho=np.nan, npar=np.nan, side='-')
    if p.ec_refract:
        return ec_ray(p, u)
    rcold = p.ec_harm * (E / (2 * np.pi * ME)) * p.bt * R0 / (p.fec * 1e9)
    cth, sth = np.cos(np.radians(p.ec_pol)), np.sin(np.radians(p.ec_pol))
    cph, sph = np.cos(np.radians(p.ec_tor)), np.sin(np.radians(p.ec_tor))
    out = dict(Rcold=rcold, miss=False)
    R = rcold
    for _ in range(40):
        disc = (p.ec_rl * cph) ** 2 - (p.ec_rl ** 2 - R ** 2)
        if disc < 0 or R > p.ec_rl:      # beam never reaches this R
            out.update(R=np.nan, Z=np.nan, rho=np.nan, npar=np.nan,
                       side='-', miss=True)
            return out
        s = (p.ec_rl * cph - np.sqrt(disc)) / cth
        Z = p.ec_zl + s * sth
        npar = p.ec_rl * cth * sph / R
        beta = np.sqrt(te_profile(p, rho_of(p, R, Z)) / MEC2_KEV)
        rnew = rcold / (1 + 0.5 * (u * beta) ** 2 - abs(npar) * u * beta)
        if abs(rnew - R) < 1e-5:
            R = rnew
            break
        R = 0.5 * (R + rnew)
    rho = rho_of(p, R, Z)
    out.update(R=R, Z=Z, rho=rho, npar=npar,
               side='LFS' if R >= p.raxis else 'HFS')
    return out


def ec_ray(p, u=None, ds=0.004, nmax=3000):
    """Absorption point with refraction: cold O-mode ray, N^2 = 1 - X (X = wpe^2/w^2),
    dr/dt = N, dN/dt = -grad(X)/2, integrated (RK4) from the mirror. N|| = N_phi (poloidal
    field neglected, N_phi R conserved). Absorption where the ray first meets the same
    Doppler-shifted resonance as ec_location. Density outside rho = 1 decays over 2 cm.
    The ne profile is the analytic one scaled to nbar (no measured profile)."""
    u = p.ec_u if u is None else u
    rcold = p.ec_harm * (E / (2 * np.pi * ME)) * p.bt * R0 / (p.fec * 1e9)
    nc = EPS0 * ME * (2 * np.pi * p.fec * 1e9) ** 2 / E ** 2
    rr = np.linspace(0.0, 1.6, 1601)
    xr = ne_profile(p, np.minimum(rr, 1.0)) / nc
    xr = np.where(rr > 1, xr * np.exp(-(rr - 1) * p.a / 0.02), xr)
    dxr = np.gradient(xr, rr)
    ka, a = p.kappa, p.a

    def deriv(y):
        x_, y_, z_, nx, ny, nz = y
        R = np.hypot(x_, y_)
        dr, zz = R - p.raxis, z_ / ka
        rho = np.hypot(dr, zz) / a
        g = np.interp(rho, rr, dxr) / (a * a * max(rho, 1e-6))   # dX/drho / (a^2 rho)
        gR, gZ = g * dr, g * zz / ka
        return np.array([nx, ny, nz, 0.5 * gR * x_ / R, 0.5 * gR * y_ / R, 0.5 * gZ]) * np.array([1, 1, 1, -1, -1, -1])

    def resid(y):
        R = np.hypot(y[0], y[1])
        rho = rho_of(p, R, y[2])
        beta = np.sqrt(te_profile(p, rho) / MEC2_KEV)
        nphi = (y[0] * y[4] - y[1] * y[3]) / R
        return rcold / R - (1 + 0.5 * (u * beta) ** 2 - abs(nphi) * u * beta), rho, nphi

    th, ph = np.radians(p.ec_pol), np.radians(p.ec_tor)
    y = np.array([p.ec_rl, 0.0, p.ec_zl,
                  -np.cos(th) * np.cos(ph), np.cos(th) * np.sin(ph), np.sin(th)])
    out = dict(Rcold=rcold, miss=False)
    g0 = resid(y)[0]
    entered = False
    for _ in range(nmax):
        k1 = deriv(y)
        k2 = deriv(y + 0.5 * ds * k1)
        k3 = deriv(y + 0.5 * ds * k2)
        k4 = deriv(y + ds * k3)
        y1 = y + ds / 6 * (k1 + 2 * k2 + 2 * k3 + k4)
        g1, rho1, nphi1 = resid(y1)
        if g0 < 0 <= g1:
            f = -g0 / (g1 - g0)
            yy = y + f * (y1 - y)
            R, Z = np.hypot(yy[0], yy[1]), yy[2]
            g, rho, nphi = resid(yy)
            out.update(R=R, Z=Z, rho=rho, npar=nphi, side='LFS' if R >= p.raxis else 'HFS')
            return out
        if np.hypot(y1[0], y1[1]) > p.ec_rl + 0.01:   # reflected back out (cut-off) or missed
            break
        entered |= rho1 < 1.0
        if entered and rho1 > 1.3:                     # crossed the plasma without meeting the resonance
            break
        y, g0 = y1, g1
    out.update(R=np.nan, Z=np.nan, rho=np.nan, npar=np.nan, side='-', miss=True)
    return out


def ec_angle_spread(p):
    """Range of the EC absorption (R, rho) for the launcher calibration error
    (+-EC_ANGLE_ERR toroidal / poloidal, Delpech 2026). Returns (Rmin, Rmax, rho_min, rho_max)."""
    dt, dp = EC_ANGLE_ERR
    R, rho = [], []
    for st in (-1, 0, 1):
        for sp in (-1, 0, 1):
            e = ec_location(replace(p, ec_tor=p.ec_tor + st * dt, ec_pol=p.ec_pol + sp * dp))
            if not e['miss']:
                R.append(e['R'])
                rho.append(e['rho'])
    if not R:
        return (np.nan,) * 4
    return min(R), max(R), min(rho), max(rho)


def eccd_current(p, ec):
    """Very rough ECCD current [kA] from zeta = 3.27 I R n19 / (P Te)."""
    if ec['miss'] or ec['rho'] > 1:
        return 0.0
    eps = ec['rho'] * p.a / p.raxis
    zeta = p.ec_zeta0 * max(1 - 1.4 * np.sqrt(eps), 0) * min(abs(ec['npar']) / 0.3, 1)
    n19 = ne_profile(p, ec['rho']) / 1e19
    te = te_profile(p, ec['rho'])
    return zeta * p.pec * 1e6 * te / (3.27 * p.raxis * n19) / 1e3


def ec_cutoff_frac(p):
    """ne0 / O-mode cut-off density"""
    nc = EPS0 * ME * (2 * np.pi * p.fec * 1e9) ** 2 / E ** 2
    return float(ne_profile(p, 0.0) / nc)


# --------------------------------------------------------------- IC
def ic_location(p):
    """H cyclotron resonance layer R and Doppler half width [m]."""
    fch = E / (2 * np.pi * MP)          # [Hz/T]
    R = p.ic_harm * fch * p.bt * R0 / (p.fic * 1e6)
    vth = np.sqrt(2 * p.ic_tmin * 1e3 * E / MP)
    dR = R * p.ic_kpar * vth / (2 * np.pi * p.fic * 1e6)
    f_axis = p.ic_harm * fch * b_tor(p, p.raxis) / 1e6
    table = [(f, p.ic_harm * fch * p.bt * R0 / (f * 1e6)) for f in IC_FREQS]
    return dict(R=R, dR=dR, rho=abs(R - p.raxis) / p.a,
                side='LFS' if R >= p.raxis else 'HFS', f_axis=f_axis, table=table)


# --------------------------------------------------------------- LH
def _dep_stats(rho, dep):
    drho = rho[0] - rho[1]
    tot = np.sum(dep) * drho
    out = dict(absorbed=float(tot))
    if tot > 1e-3:
        cum = np.cumsum(dep) * drho / tot            # from the edge inward
        for key, lev in (('rho84', 0.16), ('rho50', 0.50), ('rho16', 0.84)):
            out[key] = float(np.interp(lev, cum, rho))
        out['rho_peak'] = float(rho[np.argmax(dep)])
    else:
        for key in ('rho84', 'rho50', 'rho16', 'rho_peak'):
            out[key] = np.nan
    return out


def lh_model(p, n=400):
    """Both launchers (LH1/FAM, LH2/PAM), deposition weighted by their power.

    Returns the combined dict (rho, dep, rho16/50/84, rho_out, absorbed) with
    'launchers' = [(name, npar, P[MW], single-launcher dict), ...] for the launchers with P > 0.
    """
    ls_all = [(name, getattr(p, kn), getattr(p, kp), lh_single(p, getattr(p, kn), n))
              for name, kn, kp, _, _ in LH_LIMITS]
    ls = [x for x in ls_all if x[2] > 0]          # a launcher with P = 0 is ignored
    ptot = sum(x[2] for x in ls)
    wts = [x[2] / ptot for x in ls]
    rho = ls_all[0][3]['rho']
    dep = sum((w * x[3]['dep'] for w, x in zip(wts, ls)), np.zeros_like(rho))
    # 'ref' : accessibility and ELD curves (they do not depend on the launcher)
    res = dict(rho=rho, dep=dep, launchers=ls, ptot=ptot, ref=ls_all[0][3])
    res.update(_dep_stats(rho, dep))
    outs = [x[3]['rho_out'] for w, x in zip(wts, ls)          # only launchers that reach the core
            if w > 0 and x[3]['f_acc'] > 1e-3 and np.isfinite(x[3]['rho_out'])]
    res['rho_out'] = max(outs) if outs else np.nan
    return res


def lh_single(p, npar, n=400, nspec=21):
    """LH propagation-domain quantities and deposition versus rho for one launcher.

    n_acc  : accessibility limit (LFS and HFS mid-plane); the model needs n|| >= n_acc + lh_dacc
    n_loc  : local n|| of the launched value, n||0 Rant / R (n_phi conserved)
    n_max  : upper bound of the toroidal n|| upshift, n_loc / (1 - sqrt(-P/S) Btheta/B)
    n_eld  : strong electron Landau damping, celd / sqrt(Te)
    dep    : deposition dP/drho per launched power (its integral = absorbed fraction)

    Heuristic, calibrated with the WEST 2026 data (#66013-66028, reports/WEST_2026_LH_deposition.md):
    - the launched spectrum is a Gaussian (width lh_sigma) around npar;
    - a spectral component that is not accessible all the way to the axis on the LFS mid-plane
      (n_loc < n_acc + lh_dacc somewhere) is lost at the edge (not in dep);
    - an accessible component is absorbed on the first pass where the upshift bound reaches ELD
      (e-folding length lh_lambda in rho), and the rest after several passes with
      dP/dV ~ ne Te (hotter electrons absorb more; nothing is lost in the multi-pass phase).
    """
    rho = np.linspace(1.0, 0.0, n)
    ne = ne_profile(p, rho)
    te = te_profile(p, rho)
    q, bth = q_profile(p, rho)
    w = 2 * np.pi * p.flh * 1e9
    wpe2 = ne * E ** 2 / (EPS0 * ME)
    wpi2 = wpe2 * ME / (p.amain * MP)

    def acc(R):
        wce = E * b_tor(p, R) / ME
        S = 1 + wpe2 / wce ** 2 - wpi2 / w ** 2
        return np.sqrt(wpe2) / wce + np.sqrt(np.clip(S, 0, None)), S

    nacc_l, _ = acc(p.raxis + rho * p.a)
    nacc_h, _ = acc(p.raxis - rho * p.a)
    _, S0 = acc(p.raxis)
    x = np.sqrt(wpe2 / w ** 2 / S0) * bth / b_tor(p, p.raxis)
    up = np.where(x < 1, 1 / np.maximum(1 - x, 1e-6), np.inf)        # upshift bound factor
    neld = p.lh_celd / np.sqrt(te)
    drho = rho[0] - rho[1]
    RL, RH = p.raxis + rho * p.a, p.raxis - rho * p.a

    # launched spectrum : Gaussian, +-3 sigma
    if p.lh_sigma > 0:
        ns = npar + p.lh_sigma * np.linspace(-3, 3, nspec)
        wt = np.exp(-0.5 * ((ns - npar) / p.lh_sigma) ** 2)
        wt /= wt.sum()
    else:
        ns, wt = np.array([float(npar)]), np.array([1.0])
    nloc = ns[:, None] * p.lh_rant / RL[None, :]                      # (spectrum, rho) on the LFS path
    accessible = np.all(nloc >= nacc_l + p.lh_dacc, axis=1)           # reaches the axis
    nmx = np.minimum(nloc * up, p.lh_cap)
    # first pass : the part of [n_loc, n_max] above n_eld is absorbed with e-folding length lh_lambda
    f = np.clip(np.where(nmx > nloc, (nmx - neld) / np.maximum(nmx - nloc, 1e-6), 0.0), 0, 1)
    power = np.exp(-np.cumsum(f, axis=1) * drho / p.lh_lambda)       # left after the first pass, edge -> axis
    d1 = -np.diff(np.concatenate((np.ones((len(ns), 1)), power), axis=1), axis=1) / drho
    # multi-pass remainder : dP/dV ~ ne Te, i.e. dP/drho ~ rho ne Te
    g = rho * ne * te
    g = g / (np.sum(g) * drho)
    wa = wt * accessible
    dep = np.sum(wa[:, None] * (d1 + power[:, -1:] * g[None, :]), axis=0)
    f_acc = float(np.sum(wa))
    f_sp = float(np.sum(wa * (1 - power[:, -1])))

    # the launched n|| itself, for the n|| diagram and the summary
    nloc_l, nloc_h = npar * p.lh_rant / RL, npar * p.lh_rant / RH
    nmax_l, nmax_h = np.minimum(nloc_l * up, p.lh_cap), np.minimum(nloc_h * up, p.lh_cap)
    res = dict(rho=rho, nacc_l=nacc_l, nacc_h=nacc_h, nmax=nmax_l, nmax_h=nmax_h, neld=neld,
               nloc=nloc_l, nloc_h=nloc_h, n0=npar * p.lh_rant / p.raxis, dep=dep, x=x,
               f_acc=f_acc, f_sp=f_sp, f_mp=f_acc - f_sp)
    res.update(_dep_stats(rho, dep))
    ok = nmax_l >= neld
    res['rho_out'] = float(rho[ok][0]) if ok.any() else np.nan       # first-pass ELD domain edge
    bad = nloc_l < nacc_l + p.lh_dacc
    res['rho_acc'] = float(rho[bad][0]) if bad.any() else 0.0        # launched n|| turns back here
    return res


def lh_current(p, lh=None):
    """[kA]  I = eta P_abs / (nbar R), P_abs = LH power absorbed in the model (lh from lh_model)"""
    if lh is None:
        lh = lh_model(p)
    pabs = lh['ptot'] * lh['absorbed'] if lh['launchers'] else 0.0
    return p.lh_eta * 1e19 * pabs * 1e6 / (p.nbar * 1e19 * p.raxis) / 1e3


# --------------------------------------------------------------- summary
def summary(p):
    ec = ec_location(p)
    ic = ic_location(p)
    lh = lh_model(p)
    qa = q_profile(p, 1.0)[0]
    print('=' * 68)
    if p.prof is not None:
        pr = p.prof
        qtxt = (f"{pr['eq']} q profile" + ('' if abs(p.bt / pr['bt'] * pr['ip'] / p.ip - 1) < 1e-3 else
                                           f", rescaled x{p.bt / pr['bt'] * pr['ip'] / p.ip:.2f} as Bt/Ip")
                if p.q_meas else f'analytic q, q0 {p.q0:g}')
        tetxt = (f"Te fit to {len(pr['te_ch'])} ECE ch, rho <= {pr['rho_ch'].max():.2f}: " if len(pr['rho_ch'])
                 else 'no valid HFS ECE channel, Te not fitted: ')
        print(f"shot {pr['shot']}  t = {pr['time']:g} s  ({qtxt}; {tetxt}"
              f"Te0 {p.te0:.2f} keV, alpha_T {p.alpha_t:.2f}; measured P_LH1/P_LH2 "
              f"{pr['plh_meas'][0]:.2f}/{pr['plh_meas'][1]:.2f} MW, N_LH1/N_LH2 "
              f"{pr['npar_meas'][0]:.2f}/{pr['npar_meas'][1]:.2f})")
    print(f'Bt {p.bt:.2f} T (R0=2.5)  Ip {p.ip:.2f} MA  nbar {p.nbar:.2f}e19  '
          f'Te0 {p.te0:.1f} keV  q0 {float(q_profile(p, 0.0)[0]):.2f}  qa {float(qa):.2f}')
    print(f'  ne0 {ne_profile(p, 0.0) / 1e19:.2f}e19   q surfaces (rho): ' +
          '  '.join(f'q={v:g}: {q_surface(p, v):.2f}' for v in (1, 1.5, 2)))
    print('-' * 68)
    if ec.get('off'):
        print('EC   off (P_EC = 0)')
    elif ec['miss']:
        print('EC   beam does not reach the resonance layer')
    elif ec['rho'] > 1:
        print(f"EC   WARNING resonance outside the plasma: R {ec['R']:.3f} Z {ec['Z']:+.3f} m, rho {ec['rho']:.2f} "
              '-> no absorption in the plasma (Bt too low or too high for this frequency)')
    else:
        print(f"EC   {p.fec:.2f} GHz  cold R {ec['Rcold']:.3f} m -> absorption "
              f"R {ec['R']:.3f} Z {ec['Z']:+.3f} m  rho {ec['rho']:.2f} "
              f"({ec['side']})")
        if abs(ec['Z']) > 0.01:
            print(f"     off mid-plane: flux surface rho {ec['rho']:.2f} (q {float(q_profile(p, ec['rho'])[0]):.2f}) "
                  f"crosses the mid-plane at R {p.raxis - ec['rho'] * p.a:.3f} (HFS) / "
                  f"{p.raxis + ec['rho'] * p.a:.3f} m (LFS)")
        r0, r1, h0, h1 = ec_angle_spread(p)
        print(f"     angle error +-{EC_ANGLE_ERR[0]:g}/+-{EC_ANGLE_ERR[1]:g} deg (tor/pol): "
              f"R {r0:.3f}-{r1:.3f} m, rho {h0:.2f}-{h1:.2f}")
        other = ec_location(replace(p, ec_refract=0 if p.ec_refract else 1))
        if not other['miss']:
            print(f"     {'straight beam' if p.ec_refract else 'with refraction (cold O-mode ray)'}: "
                  f"R {other['R']:.3f} Z {other['Z']:+.3f} m  rho {other['rho']:.2f}"
                  f"  (--ec-refract {0 if p.ec_refract else 1})")
        print(f"     N|| {ec['npar']:.2f}  I_ECCD ~ {eccd_current(p, ec):.0f} kA "
              f"(P {p.pec:.1f} MW)   ne0/n_cutoff {ec_cutoff_frac(p):.2f}"
              + ('  [refraction not negligible]' if ec_cutoff_frac(p) > 0.5 else ''))
    if p.pic <= 0:
        print('IC   off (P_IC = 0)')
    else:
        print(f"IC   {p.fic:.1f} MHz  H resonance R {ic['R']:.3f} m  rho "
              f"{ic['rho']:.2f} ({ic['side']})  Doppler +-{ic['dR'] * 100:.0f} cm  "
              f"[on-axis f = {ic['f_axis']:.1f} MHz]")
        print('     nominal f [MHz] -> R [m] (rho): ' + '  '.join(
            f"{f:g}: {R:.2f} ({abs(R - p.raxis) / p.a:.2f}{'L' if R >= p.raxis else 'H'})"
            for f, R in ic['table']))
    if not lh['launchers']:
        print('LH   off (P_LH1 = P_LH2 = 0)')
    for name, npar, pw, r in lh['launchers']:
        if r['f_acc'] < 1e-3:
            txt = (f"NOT accessible (n|| < n_acc + {p.lh_dacc:g} inside rho {r['rho_acc']:.2f}): "
                   'lost at the edge')
        else:
            pa, ps = round(r['f_acc'] * 100), round(r['f_sp'] * 100)       # printed parts add up
            txt = (f"absorbed {pa} % (first pass {ps} %, "
                   f"multi-pass {pa - ps} %)  deposition rho "
                   f"{r['rho50']:.2f} ({r['rho16']:.2f}-{r['rho84']:.2f})")
            if np.isfinite(r['rho_out']):
                txt += f"  ELD domain opens at rho {r['rho_out']:.2f}"
            if r['f_acc'] < 0.99:
                txt += f"  [{100 - pa} % of the spectrum inaccessible: lost]"
        print(f"{name:8s} n||0 {npar:.2f}  P {pw:.2f} MW  {txt}")
    if np.isfinite(lh['rho50']):
        print(f"LH total  deposition rho {lh['rho50']:.2f} ({lh['rho16']:.2f}-{lh['rho84']:.2f})"
              f"  I_LH ~ {lh_current(p, lh):.0f} kA (P_abs {lh['ptot'] * lh['absorbed']:.2f} of {lh['ptot']:.2f} MW)")
    for w in hardware_warnings(p):
        print('  WARNING: ' + w)
    for n in ec_notes(p):
        print('  NOTE: ' + n)
    print('=' * 68)
    return ec, ic, lh


# --------------------------------------------------------------- scans
SCANS = (('bt', np.linspace(2.9, BT_MAX + 0.1, 46), r'$B_t$ [T]'),
         ('ip', np.linspace(0.25, 0.80, 45), r'$I_p$ [MA]'),
         ('nbar', np.linspace(1.5, 6.5, 51), r'$\bar{n}_e$ [$10^{19}$ m$^{-3}$]'),
         ('npar', np.linspace(1.4, 2.3, 31), r'launched $n_\parallel$ (LH1 = LH2)'))


def scan(p, name, values):
    """Positions versus one parameter. EC and IC as mid-plane R [m]; LH and q
    surfaces as rho (drawn at R = raxis +- rho a).
    name 'npar' sets the launched n|| of both LH launchers (EC, IC, q do not depend on it)."""
    keys = ('ec', 'ic', 'lh16', 'lh50', 'lh84', 'lhout', 'q2', 'q15')
    out = {k: np.full(len(values), np.nan) for k in keys}
    fixed = (ec_location(p), ic_location(p)) if name == 'npar' else None
    for i, v in enumerate(values):
        pi = replace(p, **({'npar1': float(v), 'npar2': float(v)} if name == 'npar' else {name: float(v)}))
        ec, ic = fixed if fixed else (ec_location(pi), ic_location(pi))
        lh = lh_model(pi)
        out['ec'][i] = pi.raxis + np.sign(ec['R'] - pi.raxis) * ec['rho'] * pi.a   # mid-plane R of the EC flux surface
        out['ic'][i] = ic['R']
        out['lh16'][i], out['lh50'][i], out['lh84'][i] = lh['rho16'], lh['rho50'], lh['rho84']
        out['lhout'][i] = lh['rho_out']
        out['q2'][i] = q_surface(pi, 2.0)
        out['q15'][i] = q_surface(pi, 1.5)
    return out


# --------------------------------------------------------------- figure
def make_figure(p, fname=None, show=False, fig=None, short=False):
    """Draw the summary figure. With fig (a matplotlib Figure, e.g. from the GUI) it is drawn
    there and nothing is saved; otherwise a new figure is saved to fname."""
    if fig is None:
        if not show:
            matplotlib.use('Agg')
        import matplotlib.pyplot as plt
        fig = plt.figure(figsize=(15, 9))
    else:
        fig.clear()

    ec, ic, lh = ec_location(p), ic_location(p), lh_model(p)
    gs = fig.add_gridspec(2, 1, hspace=0.32)
    top = gs[0].subgridspec(1, 2, wspace=0.45 if short else 0.3)   # short (GUI) : larger fonts, more room for the q / n|| labels
    ax1 = fig.add_subplot(top[0])
    ax2 = fig.add_subplot(top[1])
    bot = gs[1].subgridspec(1, len(SCANS), wspace=0.05)   # scans share the R axis : no gap needed
    axs = [fig.add_subplot(bot[0])]
    axs += [fig.add_subplot(bot[i], sharey=axs[0]) for i in range(1, len(SCANS))]
    c_ec, c_ic, c_lh = 'tab:red', 'tab:green', 'tab:blue'

    # (a) mid-plane view
    R = np.linspace(p.raxis - p.a, p.raxis + p.a, 400)
    rho = np.abs(R - p.raxis) / p.a
    ax1.plot(R, te_profile(p, rho) / p.te0, 'k-', lw=1, label=r'$T_e/T_{e0}$')
    if p.prof is not None:
        # ECE01-16 : channel R scales with Bt ; Te points only at the shot Bt
        pr = p.prof
        Rc = pr['ece_R'] * p.bt / pr['bt']
        ok = np.isfinite(pr['ece_te'])
        if abs(p.bt / pr['bt'] - 1) < 5e-3:
            u = pr['ece_used']
            ax1.plot(Rc[u], pr['ece_te'][u] / p.te0, 'ko', ms=3.5, label='ECE Te (used in fit)')
            ax1.plot(Rc[ok & ~u], pr['ece_te'][ok & ~u] / p.te0, 'o', ms=3.5, mfc='none',
                     mec='k', label='ECE Te (not in fit)')
        # channel positions marked on the fitted Te curve
        yc = te_profile(p, np.abs(Rc - p.raxis) / p.a) / p.te0
        ax1.plot(Rc[ok], yc[ok], 'k|', ms=9, mew=1.2, label='ECE01-16 position')
        ax1.plot(Rc[~ok], yc[~ok], 'rx', ms=6, mew=1.5, label='ECE (no data)')
        for k, r_, y_ in zip(pr['ece_ch'], Rc, yc):
            if R[0] <= r_ <= R[-1]:
                ax1.text(r_, y_ + 0.06, f'{k}', fontsize=5.5, ha='center', va='bottom')
    ax1.plot(R, ne_profile(p, rho) / ne_profile(p, 0.0), 'k--', lw=1, label=r'$n_e/n_{e0}$')
    lr = lh['rho']                                  # 1 -> 0 ; power density dP/dV ~ (dP/drho) / rho
    dens = np.empty_like(lr)
    dens[:-1] = lh['dep'][:-1] / lr[:-1]
    dens[-1] = dens[-2]
    dep = np.interp(rho, lr[::-1], dens[::-1])
    if np.nanmax(dep) > 0:
        ax1.fill_between(R, 0, dep / np.nanmax(dep) * 0.6, color=c_lh, alpha=0.3,
                         label='LH power density (heuristic, a.u.)')
    if not ec['miss']:
        # this axis is the mid-plane : an off-mid-plane absorption is drawn at the mid-plane R of its
        # flux surface (same side), the actual R is added as a thin dashed line
        mid = lambda e: p.raxis + np.sign(e['R'] - p.raxis) * e['rho'] * p.a
        lo, hi = sorted(mid(ec_location(p, u)) for u in (1.5, 3.5))
        ax1.axvspan(lo, hi, color=c_ec, alpha=0.25)
        if abs(ec['Z']) > 0.01:
            ax1.axvline(mid(ec), color=c_ec, label=f"EC flux surface (rho {ec['rho']:.2f}) at mid-plane")
            ax1.axvline(ec['R'], color=c_ec, ls='--', lw=0.8,
                        label=f"EC absorption R (at Z={ec['Z'] * 100:+.0f} cm)")
        else:
            ax1.axvline(ec['R'], color=c_ec, label='EC absorption')
    if not ec.get('off'):
        ax1.axvline(ec['Rcold'], color=c_ec, ls=':', label='EC cold resonance')
    if p.pic > 0:
        ax1.axvspan(ic['R'] - ic['dR'], ic['R'] + ic['dR'], color=c_ic, alpha=0.2)
        ax1.axvline(ic['R'], color=c_ic, label='IC H resonance')
    ax1.axvline(p.raxis, color='gray', lw=0.6)
    axq = ax1.twinx()
    axq.plot(R, q_profile(p, rho)[0], color='tab:purple', lw=1.5)
    for qv in (2,):
        rq = q_surface(p, qv)
        if np.isfinite(rq):
            for sgn in (-1, 1):
                axq.plot(p.raxis + sgn * rq * p.a, qv, 'o', color='tab:purple', ms=4)
            axq.text(p.raxis + rq * p.a + 0.005, qv + 0.1, f'q={qv:g}',
                     color='tab:purple', fontsize=8)
    axq.set_ylabel('q', color='tab:purple')
    axq.set_ylim(0, 6)
    ax1.set_xlim(R[0], R[-1])
    ax1.set_ylim(0, 1.7)   # head room for the legend
    ax1.set_xlabel('R [m]  (mid-plane)')
    ax1.set_ylabel('normalised')
    ax1.legend(fontsize=7, loc='upper right', ncol=2)
    if short:
        ax1.set_title(f'Bt {p.bt:.2f} T, Ip {p.ip:.3f} MA, q0 {float(q_profile(p, 0.0)[0]):.2f}, '
                      rf'Te0 {p.te0:.2f} keV, $\bar n_e$ {p.nbar:.2f}e19', fontsize=10)
    else:
        ax1.set_title((f"#{p.prof['shot']} t={p.prof['time']:g}s  " if p.prof is not None else '')
                      + f'Bt {p.bt:.2f} T, Ip {p.ip:.2f} MA, '
                      rf'$\bar n_e$ {p.nbar:.1f}e19, Te0 {p.te0:.1f} keV, q0 {float(q_profile(p, 0.0)[0]):.2f}',
                      fontsize=10)

    # (b) LH n|| diagram versus mid-plane R (HFS and LFS mirrored about the axis)
    r = lh['rho']                                   # 1 -> 0
    Rm = np.concatenate((p.raxis - r * p.a, (p.raxis + r * p.a)[::-1]))

    def mir(v):
        return np.concatenate((v, v[::-1]))

    l0 = lh['ref']
    nacc = np.concatenate((l0['nacc_h'], l0['nacc_l'][::-1])) + p.lh_dacc
    ax2.plot(Rm, mir(l0['neld']), color='tab:red', label=rf"ELD: {p.lh_celd:g}/$\sqrt{{T_e}}$")
    ax2.plot(Rm, nacc, color='k', label=f'accessibility (+{p.lh_dacc:g})' if p.lh_dacc else 'accessibility')
    for (name, npar, pw, x), col in zip(lh['launchers'], ('tab:blue', 'tab:cyan')):
        lab = f'{name} n$_\\parallel$={npar:g}, {pw:.1f} MW ({x["f_acc"] * 100:.0f} % acc.)'
        nmx = np.concatenate((x['nmax_h'], x['nmax'][::-1]))
        ax2.plot(Rm, nmx, color=col, label=lab + ': max upshift')
        ax2.plot(Rm, np.concatenate((x['nloc_h'], x['nloc'][::-1])), color=col, ls=':')
        lowb = np.maximum(mir(x['neld']), nacc)
        if pw > 0 and x['f_acc'] > 1e-3:              # no shading if the spectrum is lost at the edge
            ax2.fill_between(Rm, lowb, nmx, where=nmx >= lowb, color=col, alpha=0.15)
    if np.isfinite(lh['rho50']):
        for sgn in (-1, 1):
            ax2.axvspan(p.raxis + sgn * lh['rho16'] * p.a, p.raxis + sgn * lh['rho84'] * p.a,
                        color='orange', alpha=0.2)
            ax2.axvline(p.raxis + sgn * lh['rho50'] * p.a, color='orange',
                        label='deposition (heuristic)' if sgn < 0 else None)
    ax2.axvline(p.raxis, color='gray', lw=0.6)
    ax2.set_xlim(Rm[0], Rm[-1])
    ax2.set_ylim(1, p.lh_cap + 3.5)   # head room for the legend
    ax2.set_xlabel('R [m]  (mid-plane)')
    ax2.set_ylabel(r'$n_\parallel$')
    ax2.legend(fontsize=7, loc='upper center', ncol=2)
    if short:
        ax2.set_title('LH n|| (shaded: first-pass ELD)', fontsize=10)
    else:
        ax2.set_title(f'LH {p.flh:g} GHz (dotted: launched n|| x Rant/R, shaded: first-pass ELD)',
                      fontsize=10)

    # (c) scans : mid-plane R of each deposition versus Bt, Ip, ne
    rlo, rhi = p.raxis - p.a, p.raxis + p.a

    def inside(v):
        return np.where((v >= rlo) & (v <= rhi), v, np.nan)

    for ax, (name, vals, label) in zip(axs, SCANS):
        s = scan(p, name, vals)
        for sgn in (-1, 1):
            first = sgn < 0
            ax.fill_between(vals, p.raxis + sgn * s['lh16'] * p.a, p.raxis + sgn * s['lh84'] * p.a,
                            color=c_lh, alpha=0.25)
            ax.plot(vals, p.raxis + sgn * s['lh50'] * p.a, color=c_lh,
                    label='LH (heuristic)' if first else None)
            ax.plot(vals, p.raxis + sgn * s['lhout'] * p.a, color=c_lh, ls=':', lw=1,
                    label='LH ELD domain edge' if first else None)
            ax.plot(vals, p.raxis + sgn * s['q2'] * p.a, color='tab:purple', lw=1,
                    label='q=2' if first else None)
        ax.plot(vals, inside(s['ec']), color=c_ec, label='EC absorption (flux surface at mid-plane)')
        if p.pic > 0:
            ax.plot(vals, inside(s['ic']), color=c_ic, label=f'IC {p.fic:g} MHz')
        if name == 'bt' and p.pic > 0:
            for f in sorted(set(IC_FREQS) | {p.fic}):
                main = abs(f - p.fic) < 0.1
                pf = replace(p, fic=f)
                rr = inside(np.array([ic_location(replace(pf, bt=float(v)))['R'] for v in vals]))
                if not main:
                    ax.plot(vals, rr, color=c_ic, lw=0.6, alpha=0.6)
                ok = np.where(np.isfinite(rr))[0]
                if len(ok):
                    j = ok[(3 * len(ok)) // 4] if main else ok[len(ok) // 4]
                    ax.text(vals[j], rr[j], f'{f:g}', color=c_ic, fontsize=8 if main else 6,
                            fontweight='bold' if main else 'normal', ha='center', va='bottom')
        ax.axhline(p.raxis, color='gray', lw=0.6)
        if name == 'npar':                          # present n|| of each launcher in use
            for lname, npar, pw, _ in lh['launchers']:
                ax.axvline(npar, color='k', lw=0.5, ls=':')
                ax.text(npar, rhi, ' ' + lname.split('/')[0], fontsize=7, rotation=90, ha='left', va='top')
        else:
            ax.axvline(getattr(p, name), color='k', lw=0.5, ls=':')
        ax.set_ylim(rlo, rhi)
        ax.set_xlim(vals[0], vals[-1])
        # neighbouring panels touch : drop a tick label at a shared edge
        span = vals[-1] - vals[0]
        ax.set_xticks([t for t in ax.get_xticks()
                       if (ax is axs[0] or t > vals[0] + 0.04 * span)
                       and (ax is axs[-1] or t < vals[-1] - 0.04 * span)])
        ax.set_xlim(vals[0], vals[-1])
        ax.set_xlabel(label)
        if ax is axs[0]:
            ax.set_ylabel('R [m]  (mid-plane)')
        else:
            ax.tick_params(labelleft=False)
    ttl = fig.add_subplot(bot[:], frameon=False)    # title centred over all the scans
    ttl.set_xticks([]); ttl.set_yticks([])
    if short:
        ttl.set_title('scans (other parameters fixed)', fontsize=9)
    else:
        ttl.set_title('scans: other parameters (incl. Te0, profile shapes) held fixed'
                         + ('; measured q scaled as Bt/Ip' if (p.prof is not None and p.q_meas) else '; analytic q, q0 fixed'),
                         fontsize=9)
    if fname is None:
        return fig
    os.makedirs(os.path.dirname(os.path.abspath(fname)), exist_ok=True)
    fig.savefig(fname, dpi=130, bbox_inches='tight')
    print('saved', fname)
    if show:
        plt.show()
    return fig


# --------------------------------------------------------------- main
if __name__ == '__main__':
    d = Params()
    ap = argparse.ArgumentParser(description=__doc__,
                                 formatter_class=argparse.RawDescriptionHelpFormatter)
    for name, val in vars(d).items():
        if name == 'prof':
            continue
        ap.add_argument('--' + name.replace('_', '-'), type=type(val),
                        default=argparse.SUPPRESS, help=f'(default {val})')
    ap.add_argument('--shot', type=int, default=0, help='read profiles from this shot')
    ap.add_argument('--time', type=float, default=None, help='[s] time for --shot')
    ap.add_argument('--dt', type=float, default=0.25, help='[s] half averaging window')
    ap.add_argument('--out', default=None)
    ap.add_argument('--show', action='store_true')
    args = vars(ap.parse_args())
    out, show = args.pop('out'), args.pop('show')
    shot, time, dt = args.pop('shot'), args.pop('time'), args.pop('dt')
    if shot:
        if time is None:
            ap.error('--shot needs --time')
        p = replace(load_shot(shot, time, dt), **args)   # explicit options win
    else:
        p = Params(**args)
    if out is None:
        out = os.path.join(os.path.dirname(os.path.abspath(__file__)), 'figs', 'eitb',
                           f'west_hcd_location_{shot}.png' if shot else 'west_hcd_location.png')
    summary(p)
    make_figure(p, out, show=show)
