#!/usr/bin/env python
"""ITB, MHD and transport-event metrics of one WEST shot (for west_quicklook.py).

All data through west_io.py (fluctana westdata : hdf5 file if it exists, otherwise IMAS with
imas_west on altair). The logic follows the survey tools (itb_metrics.py, inv_scan.py, mte_scan.py),
which read the hdf5 files directly and therefore do not run on altair.

  MHD   : a coherent mode = a well-defined peak in the spectrum of a Mirnov coil (MC06), in 50 ms
          blocks of each contiguous acquisition segment (mean of 5 Hann spectra of 10 ms, 100 Hz
          resolution) : peak = max of spectrum / background in 0.3-20 kHz, background = running median
          over 2 kHz (a broad bump is background); MHD active if peak >= mode_peak (default 10; noise
          gives a median of 2.8 and at most about 6). Times without Mirnov data (gaps, NaN, constant
          signal) are 'not measured' (never counted as quiet). The 0-20 kHz rms in 2 ms blocks (with a
          running 10th-percentile floor over 1 s) is kept for the MHD change at an event.
  ITB   : Te gradient from the HFS SECE channels (LFS can be non-thermal with LH), 20 ms bins :
          R/L_Te = R0 (dTe/dR) / Te between neighbouring channels, at r = 0.10-0.25 m and its maximum
          in 0.05 < r < 0.32 m; rho*_T = rho_s / L_Te (Tresset 2002, ITB if > 0.014) for reference.
          What matters is a sudden jump of the gradient (bifurcation) rather than its absolute
          value : R/L_Te_max is smoothed (running median 0.1 s, so that single collapses do not count)
          and a jump is a change of the mean over 0.2 s after and before a time (step / noise >= 4 and
          >= 25 %) that persists over the next 0.2 s too. Only jumps in the heated flat-top count (an
          ohmic profile evolution after the ramp-up is not an ITB). rise = 10-90 % time of the change.
          A jump at constant heating power with rise <= 0.15 s is a bifurcation candidate; one with a power
          step > 0.2 MW within +-0.2 s is 'with power step', a slower one 'gradual'.
          ITB period : from an upward jump while the smoothed R/L_Te_max stays above the middle of its
          levels before and after the jump (shorter dips <= 0.1 s ignored), within the heating.
  events: step template on Te/base - 1 (inv_scan.steps) :
          ST     central collapse (center step <= -3 %)
          INV    center rise >= 3.5 % with drops on both sides at 0.08-0.20 m (off-axis collapse), not
                 within 15 ms after an ST (gc_scan.py)
          GLOBAL >= 80 % of the channels change by >= 2 % with the same sign
          MTE    quiet center, 2-3 neighbouring channels drop by >= 1.5 % off axis, rise >= 1 % just
                 outside, no other drop inward, not within 15 ms after / 12 ms before an ST, no heating
                 step; MHD change at the event = MC rms after / before (+-10 ms), ok if 0.67-1.5
  candidate windows : ITB period, MHD quiet (no coherent mode >= 90 % of the time), heating
          constant, at least 0.3 s. Without an ITB period, quiet heated windows are listed instead.
  analysis windows  : every period of quasi-stationary heating (> 0.3 MW, within 0.2 MW of its 0.2 s
          running median) of at least 0.3 s, split into pieces of <= win_len (1 s), each with its ITB and
          MHD numbers (window_metrics) and a class : 'cand' (ITB >= 50 % of the time, Mirnov measured
          >= 90 %, coherent mode <= 10 % of the time), 'itb_mhd' (ITB with more MHD), 'mhd' (mode >= 30 %),
          'nomc' (Mirnov measured < 50 %) or ''.
"""
import time

import numpy as np

import west_io as wio

CENTER_OFFSET = -0.027      # [m] plasma center in the SECE R coordinate = EQ R_axis + CENTER_OFFSET (survey)
R0 = 2.5                    # [m]
M_D = 3.344e-27             # [kg] deuteron
QE = 1.602e-19
TRESSET = 0.014             # rho*_T ITB criterion
RGRID = (0.10, 0.15, 0.20, 0.25)   # [m] minor radius of the R/L_Te traces (HFS)

DEFAULTS = dict(
    mc='MC06', band=(0.0, 20e3), mc_dt=0.002, floor_pct=10.0, floor_win=1.0, mhd_thr=3.0, mhd_smooth=0.010,
    mode_peak=10.0, mode_fmin=0.3e3, mode_blk=0.05, mode_sub=0.01,
    itb_dt=0.020, jump_smooth=0.10, jump_win=0.20, jump_z=4.0, jump_rel=0.25, jump_sep=0.30, jump_rise=0.15,
    dp_step=0.2e6,
    win_min=0.3, win_len=1.0, quiet_frac=0.9, heat_min=0.3e6,
    st_cmin=3.0, inv_smin=1.5, inv_cmin=3.5, glob_min=2.0, mte_drop=1.5, mte_rise=1.0, mte_quiet=0.8, mte_rmin=0.05,
)


def _log(verbose, *a):
    if verbose:
        print(*a, flush=True)


# ----------------------------------------------------------------- reading
def _sum_channels(d):
    """(time, sum over the channels [W]) of a west_io.channels() result, NaN (flags) counted as 0."""
    if d is None:
        return None
    return d['time'], np.clip(np.nansum(d['data'], axis=0), 0, None)


def read_shot(shot, mc='MC06', verbose=True, occ=1):
    """All the signals of the quick-look (dict); raises FileNotFoundError without Ip.
    occ : equilibrium occurrence (1 : NICE with polarimetry, 0 : NICE magnetics only; the other one is
    used if it does not exist, eq['occ'] tells which). The Mirnov coils are always magnetics occurrence 1."""
    t0 = time.time()
    out = dict(shot=shot)
    ip = wio.signal(shot, 'Ip')
    if ip is None:
        raise FileNotFoundError(f'no Ip for shot {shot} (hdf5 file or IMAS)')
    out['ip'] = (ip[0], np.abs(ip[1]) / 1e6)
    _log(verbose, f'  Ip ({time.time() - t0:.1f} s)')
    for key, cl in (('lh', ['P_LH1-2']), ('ic', ['P_ICH1-3']), ('ec', ['P_ECH'])):
        out[key] = _sum_channels(wio.channels(shot, cl))
    for key, cn in (('ne', 'ne'), ('bt', 'Bt'), ('prad', 'P_rad_core')):
        out[key] = wio.signal(shot, cn)
    _log(verbose, f'  heating, ne, Bt, P_rad ({time.time() - t0:.1f} s)')
    eq = wio.equilibrium(shot, occ=occ)
    if eq is not None and not _eq_ok(eq):
        _log(verbose, '  equilibrium without valid profiles: not used')
        eq = None
    if eq is not None:
        # R_axis and q0 from the profiles (identical to the scalar signals; saves two IMAS reads)
        eq['R_axis_t'] = (eq['TIME'], 0.5 * (eq['R_IN'][:, 0] + eq['R_OUT'][:, 0]))
        eq['q_axis_t'] = (eq['TIME'], eq['Q'][:, 0])
        eq['shear_q2_t'] = shear_q2(eq)
    out['eq'] = eq
    out['occ_req'] = occ
    _log(verbose, f'  equilibrium ({time.time() - t0:.1f} s)')
    out['sece'] = wio.channels(shot, ['SECE01-25'])
    _log(verbose, f'  SECE ({time.time() - t0:.1f} s)')
    out['fece_cov'] = wio.fece_coverage(shot)        # time segments of the fast ECE (time only, not the data)
    _log(verbose, f'  FECE coverage ({time.time() - t0:.1f} s)')
    out['mc_name'] = mc
    out['mc'] = wio.channels(shot, [mc])
    _log(verbose, f'  {mc} ({time.time() - t0:.1f} s)')
    out['read_at'] = time.strftime('%Y-%m-%d %H:%M:%S')
    return out


def _eq_ok(eq):
    """Equilibrium with time-resolved Q, R_IN, R_OUT profiles of matching shapes and some finite axis values."""
    try:
        Q, RI, RO = (np.asarray(eq[k], float) for k in ('Q', 'R_IN', 'R_OUT'))
        nt = len(eq['TIME'])
        if Q.ndim != 2 or Q.shape != RI.shape or Q.shape != RO.shape or Q.shape[0] != nt or Q.shape[1] < 3:
            return False
        return bool(np.isfinite(RI[:, 0] + RO[:, 0]).any())
    except (KeyError, TypeError, ValueError):
        return False


def plasma_window(d):
    """(t_start, t_end) with Ip > 10 % of its maximum, and the flat-top : Ip > 85 % of the plateau level
    (median of Ip above half the maximum, so that a short overshoot does not shrink the flat-top)."""
    t, ip = d['ip']
    ok = np.isfinite(ip)
    if not ok.any() or np.nanmax(ip) <= 0:
        raise ValueError(f"no plasma current in shot {d['shot']} (Ip missing or zero)")
    mx = np.nanmax(ip)
    on = np.where(ok & (ip > 0.1 * mx))[0]
    level = np.nanmedian(ip[ok & (ip > 0.5 * mx)])
    ft = np.where(ok & (ip > 0.85 * level))[0]
    pt = (float(t[on[0]]), float(t[on[-1]]))
    ftw = (float(t[ft[0]]), float(t[ft[-1]])) if len(ft) else pt
    return pt, ftw


def heating(d, tg):
    """Total heating power LH + IC + EC [W] on the time grid tg (0 where a system has no data)."""
    p = np.zeros_like(tg)
    for k in ('lh', 'ic', 'ec'):
        if d.get(k) is not None:
            t, x = d[k]
            p += np.interp(tg, t, np.nan_to_num(x), left=0, right=0)
    return p


def center_R(d, t):
    """Plasma center in the SECE R coordinate at times t (EQ R_axis + CENTER_OFFSET; 2.5 m without EQ)."""
    eq = d.get('eq')
    if eq is not None and 'R_axis_t' in eq:
        ta, ra = eq['R_axis_t']
        ok = np.isfinite(ra) & np.isfinite(ta)
        if ok.any():
            return np.interp(t, ta[ok], ra[ok]) + CENTER_OFFSET
    return np.full_like(np.asarray(t, float), 2.5 + CENTER_OFFSET)


def shear_q2(eq):
    """(time, magnetic shear s = (rho/q) dq/drho at the outermost q = 2 crossing), rho = mid-plane half
    width normalised to the boundary (as check_west_plasma_control.py; NaN without a q = 2 surface)."""
    Q = eq['Q']
    rho = (eq['R_OUT'] - eq['R_IN']) / 2
    rho = rho / rho[:, -1:]
    nr = Q.shape[1]
    cross = np.sign(Q[:, :-1] - 2.0) * np.sign(Q[:, 1:] - 2.0) < 0
    it = np.where(cross.any(axis=1))[0]
    s = np.full(len(Q), np.nan)
    if len(it):
        j = (nr - 2) - np.argmax(cross[it, ::-1], axis=1)
        j0, j1 = np.clip(j - 2, 0, nr - 1), np.clip(j + 3, 0, nr - 1)       # gradient over a few grid points
        w = (2.0 - Q[it, j]) / (Q[it, j + 1] - Q[it, j])
        rq = rho[it, j] + w * (rho[it, j + 1] - rho[it, j])
        s[it] = rq / 2.0 * (Q[it, j1] - Q[it, j0]) / (rho[it, j1] - rho[it, j0])
    return eq['TIME'], s


def q_surfaces(eq, levels=(1.0, 1.5, 2.0), ncross=2):
    """Mid-plane R of the q = level crossings (HFS from R_IN, LFS from R_OUT) in the SECE R coordinate,
    up to ncross crossings from the axis outward : dict(t, level: (H [nt, ncross], L [nt, ncross]))."""
    if eq is None or 'R_OUT' not in eq:
        return None
    t, Q, RI, RO = eq['TIME'], eq['Q'], eq['R_IN'], eq['R_OUT']
    out = {'t': t}
    for lv in levels:
        H = np.full((len(t), ncross), np.nan)
        L = np.full((len(t), ncross), np.nan)
        for i in range(len(t)):
            dq = Q[i] - lv
            idx = np.where(np.sign(dq[:-1]) * np.sign(dq[1:]) < 0)[0][:ncross]
            for k, j in enumerate(idx):
                w = dq[j] / (dq[j] - dq[j + 1])
                H[i, k] = RI[i, j] + w * (RI[i, j + 1] - RI[i, j]) + CENTER_OFFSET
                L[i, k] = RO[i, j] + w * (RO[i, j + 1] - RO[i, j]) + CENTER_OFFSET
        out[lv] = (H, L)
    return out


# ----------------------------------------------------------------- ECE
def _lowpass(x, fs, fH):
    """FFT low-pass (0-fH Hz) of each row."""
    X = np.fft.rfft(x, axis=-1)
    X[..., np.fft.rfftfreq(x.shape[-1], 1 / fs) > fH] = 0
    return np.fft.irfft(X, n=x.shape[-1], axis=-1)


def prep_ece(sece, trange, min_te=100.0, base_fH=10.0):
    """Valid SECE channels in trange, sorted by R : dict(time, clist, R, data [eV], base, norm = data/base - 1,
    noisy [bool]). base = 0-10 Hz low-pass over the whole trange (slow trend)."""
    if sece is None:
        return None
    t = sece['time']
    m = (t >= trange[0]) & (t <= trange[1])
    if m.sum() < 100:
        return None
    D = sece['data'][:, m]
    rpos = np.asarray(sece['rpos'], float)
    keep = []
    for i, x in enumerate(D):
        ok = np.isfinite(x)
        if np.isfinite(rpos[i]) and ok.mean() > 0.95 and np.mean(x[ok] > min_te) > 0.95 and np.nanstd(x) > 1:
            keep.append(i)
    if not keep:
        return None
    tt = t[m]
    X = np.array([np.interp(tt, tt[np.isfinite(D[i])], D[i][np.isfinite(D[i])]) for i in keep])   # fill flagged samples
    R = rpos[keep]
    o = np.argsort(R)
    X, R = X[o], R[o]
    cl = [sece['clist'][keep[i]] for i in o]
    fs = 1 / np.median(np.diff(tt))
    base = _lowpass(X, fs, base_fH)
    norm = np.where(base > min_te, X / np.maximum(base, min_te) - 1.0, 0.0)
    dd = np.diff(X, axis=1)
    mad = np.median(np.abs(dd - np.median(dd, axis=1, keepdims=True)), axis=1) * 1.4826
    rn = mad / np.maximum(np.median(base, axis=1), 1.0)
    noisy = rn > 1.7 * np.median(rn)
    return dict(time=tt, clist=cl, R=R, data=X, base=base, norm=norm, noisy=noisy, fs=fs)


# ----------------------------------------------------------------- MHD
def band_rms(t, x, band=(0.0, 20e3), dt=0.002, segs=None):
    """rms amplitude of x in the frequency band, in blocks of dt [s], in each contiguous acquisition
    segment (mc_segments : gaps and time going backward split, overlaps trimmed). Blocks with NaN samples
    or a constant signal (no data, saturation) get rms NaN (not measured). Returns (block centre times
    (increasing), rms, band used, segment id per block); no blocks if the band is above Nyquist."""
    segs = mc_segments(t) if segs is None else segs
    dtp = np.diff(t)
    fs = 1 / np.median(dtp[dtp > 0])
    hi = min(band[1], 0.49 * fs)
    n = max(int(round(dt * fs)), 16)
    f = np.fft.rfftfreq(n, 1 / fs)
    sel = (f >= band[0]) & (f <= hi)
    tc, rms, segid = [], [], []
    if not sel.any():
        segs = []
    for k, (a, b) in enumerate(segs):
        nb = (b - a) // n
        if nb < 1:
            continue
        seg = x[a:a + nb * n].reshape(nb, n)
        bad = ~np.isfinite(seg).all(axis=1)
        seg = np.nan_to_num(seg)
        bad |= np.ptp(seg, axis=1) == 0
        seg = seg - seg.mean(axis=1, keepdims=True)
        X = np.fft.rfft(seg, axis=1)
        p = 2 * np.sum(np.abs(X[:, sel]) ** 2, axis=1) / n ** 2      # one-sided band power (Parseval)
        p[bad] = np.nan
        tc.append(t[a:a + nb * n].reshape(nb, n).mean(axis=1))
        rms.append(np.sqrt(p))
        segid.append(np.full(nb, k))
    if not tc:
        return np.array([]), np.array([]), (band[0], hi), np.array([], int)
    return np.concatenate(tc), np.concatenate(rms), (band[0], hi), np.concatenate(segid)


def mc_segments(t):
    """Index ranges [(a, b), ...] of the contiguous Mirnov acquisition segments in time order : split where
    the time step is > 1.5 sampling periods (gap) or <= 0 (the next trigger window starts earlier, as in
    the IMAS data of some shots). A segment that starts before the previous one ends is used only after it."""
    if len(t) < 2:
        return []
    dt = np.diff(t)
    fs = 1 / np.median(dt[dt > 0])
    brk = np.where((dt > 1.5 / fs) | (dt <= 0))[0]
    out = []
    for a, b in zip(np.r_[0, brk + 1], np.r_[brk + 1, len(t)]):
        if out:
            a = max(a, a + int(np.searchsorted(t[a:b], t[out[-1][1] - 1], side='right')))   # overlap trimmed
        if b - a > 1:
            out.append((int(a), int(b)))
    return sorted(out, key=lambda ab: t[ab[0]])


def running_floor(t, x, seg, win=1.0, pct=10.0, step=0.05):
    """Running low percentile of x over win [s], evaluated every step [s] and interpolated, separately
    in each segment (seg id per point)."""
    fl = np.full(len(x), np.nan)
    for k in np.unique(seg):
        m = np.where(seg == k)[0]
        ts, xs = t[m], x[m]
        if len(ts) < 5:
            continue
        g = np.arange(ts[0], ts[-1] + step, step)
        lo = np.searchsorted(ts, g - win / 2)
        hi = np.searchsorted(ts, g + win / 2)
        v = np.array([np.nanpercentile(xs[a:b], pct) if b > a else np.nan for a, b in zip(lo, hi)])
        ok = np.isfinite(v)
        if ok.any():
            fl[m] = np.interp(ts, g[ok], v[ok])
    return fl


def _runmed(x, n):
    """Running median over n points (n odd), NaN ignored."""
    n = max(int(n) | 1, 1)
    if n == 1 or len(x) < n:
        return x.copy()
    h = n // 2
    xp = np.pad(x, h, mode='edge')
    w = np.lib.stride_tricks.sliding_window_view(xp, n)
    return np.nanmedian(w, axis=1)


def mhd_metric(d, ftw, p=DEFAULTS):
    """MHD activity from the Mirnov coil : dict(t, rms, floor, ratio (smoothed), active, band) or None."""
    mc = d.get('mc')
    if mc is None:
        return None
    t, x = mc['time'], mc['data'][0]
    tc, rms, band, seg = band_rms(t, x, p['band'], p['mc_dt'])
    if not len(tc) or not np.isfinite(rms).any():
        return None
    floor = running_floor(tc, rms, seg, p['floor_win'], p['floor_pct'])
    ratio = np.empty_like(rms)
    for k in np.unique(seg):                       # smoothing inside each segment (levels can differ)
        m = seg == k
        with np.errstate(invalid='ignore'):
            ratio[m] = _runmed(rms[m] / np.maximum(floor[m], 1e-30), round(p['mhd_smooth'] / p['mc_dt']))
    ratio[~np.isfinite(rms) | ~np.isfinite(floor)] = np.nan   # blocks without data stay 'not measured'
    back = np.where(np.diff(t) <= 0)[0]             # trigger windows starting before the previous one ends
    overlaps = [(float(t[j + 1]), float(t[j])) for j in back]
    fband = (max(p['band'][0], p['mode_fmin']), p['band'][1])
    mt, mpk, mf = coherent_peaks(t, x, fband, p['mode_blk'], p['mode_sub'])
    with np.errstate(invalid='ignore'):
        return dict(t=tc, rms=rms, floor=floor, ratio=ratio, active=ratio > p['mhd_thr'], band=band, thr=p['mhd_thr'],
                    seg=seg, dt=p['mc_dt'], overlaps=overlaps, mode_band=fband,
                    mode_t=mt, mode_peak=mpk, mode_f=mf, mode_blk=p['mode_blk'], mode_thr=p['mode_peak'])


def coherent_peaks(t, x, band, blk=0.05, sub=0.01, bg_width=2e3):
    """Strongest well-defined spectral peak of the Mirnov signal in blocks of blk [s] of each acquisition
    segment : power spectrum = mean of the sub [s] Hann spectra in the block (5 averages); background =
    running median over bg_width [Hz] (so a broad bump is background); peak = max of spectrum / background
    in the band (white or red noise : median 2.8, max about 6). Returns (block centre times, peak ratio
    (NaN without data), frequency of the peak [Hz])."""
    from scipy.ndimage import median_filter
    segs = mc_segments(t)
    if not segs:
        return np.array([]), np.array([]), np.array([])
    dtp = np.diff(t)
    fs = 1 / np.median(dtp[dtp > 0])
    n = max(int(round(sub * fs)), 32)
    m = max(int(round(blk / sub)), 1)
    f = np.fft.rfftfreq(n, 1 / fs)
    sel = (f >= band[0]) & (f <= min(band[1], 0.49 * fs))
    if sel.sum() < 5:
        return np.array([]), np.array([]), np.array([])
    nb = max(int(round(bg_width / (f[1] - f[0]))) | 1, 3)
    win = np.hanning(n)
    T, FR, F = [], [], []
    for a, b in segs:
        k = (b - a) // (n * m)
        if k < 1:
            continue
        X = x[a:a + k * m * n].reshape(k, m, n)
        bad = ~np.isfinite(X).all(axis=(1, 2))
        X = np.nan_to_num(X)
        bad |= np.ptp(X.reshape(k, -1), axis=1) == 0
        X = X - X.mean(axis=-1, keepdims=True)
        P = (np.abs(np.fft.rfft(X * win, axis=-1)) ** 2).mean(axis=1)[:, sel]
        bg = median_filter(P, size=(1, nb), mode='nearest')
        q = P / np.maximum(bg, 1e-300)
        fr = q.max(axis=1)
        fl = f[sel][np.argmax(q, axis=1)]
        fr[bad] = np.nan
        T.append(t[a:a + k * m * n].reshape(k, m * n).mean(axis=1))
        FR.append(fr)
        F.append(fl)
    if not T:
        return np.array([]), np.array([]), np.array([])
    T, FR, F = np.concatenate(T), np.concatenate(FR), np.concatenate(F)
    o = np.argsort(T)
    return T[o], FR[o], F[o]


def mode_on(mhd, tg):
    """(mode, frequency [Hz], ok) on the time grid tg : mode = peak ratio of the nearest block (within one
    block length) >= the threshold; ok = such a block with data exists."""
    if mhd is None or len(mhd.get('mode_t', ())) < 2:
        return np.zeros(len(tg), bool), np.full(len(tg), np.nan), np.zeros(len(tg), bool)
    mt = mhd['mode_t']
    i = np.clip(np.searchsorted(mt, tg), 1, len(mt) - 1)
    near = np.where(np.abs(mt[i] - tg) < np.abs(mt[i - 1] - tg), i, i - 1)
    pk = np.where(np.abs(mt[near] - tg) <= mhd['mode_blk'], mhd['mode_peak'][near], np.nan)
    ok = np.isfinite(pk)
    with np.errstate(invalid='ignore'):
        mode = pk >= mhd['mode_thr']
    return mode, np.where(mode, mhd['mode_f'][near], np.nan), ok


def mhd_quiet_on(mhd, tg, thr):
    """(quiet, measured) on the time grid tg : measured = a Mirnov block with data within 2 block lengths."""
    if mhd is None or len(mhd['t']) < 2:
        return np.zeros(len(tg), bool), np.zeros(len(tg), bool)
    i = np.clip(np.searchsorted(mhd['t'], tg), 1, len(mhd['t']) - 1)
    near = np.where(np.abs(mhd['t'][i] - tg) < np.abs(mhd['t'][i - 1] - tg), i, i - 1)
    r = mhd['ratio'][near]
    measured = (np.abs(mhd['t'][near] - tg) <= 2 * mhd['dt']) & np.isfinite(r)
    with np.errstate(invalid='ignore'):
        return measured & (r <= thr), measured


def mhd_ratio_at(mhd, t0, w=(0.001, 0.010)):
    """MC rms after / before an event at t0 (mean over [t0+1, t0+10] ms / [t0-10, t0-1] ms)."""
    if mhd is None:
        return None
    t, r = mhd['t'], mhd['rms']
    pre = r[(t >= t0 - w[1]) & (t <= t0 - w[0])]
    post = r[(t >= t0 + w[0]) & (t <= t0 + w[1])]
    pre, post = pre[np.isfinite(pre)], post[np.isfinite(post)]
    if len(pre) < 2 or len(post) < 2:
        return None
    return float(np.mean(post) / max(np.mean(pre), 1e-30))


# ----------------------------------------------------------------- ITB
def gradient_metrics(E, d, trange, p=DEFAULTS):
    """HFS Te gradient in bins of p['itb_dt'] : dict(t, RLT [len(RGRID), nt], RLT_max, r_max, rhoT_max, Te0)."""
    tb = np.arange(trange[0], trange[1] - p['itb_dt'] + 1e-9, p['itb_dt'])
    good = ~E['noisy']
    R, X, t = E['R'][good], E['data'][good], E['time']
    rc = center_R(d, tb + p['itb_dt'] / 2)
    bt = d.get('bt')
    btv = np.abs(np.interp(tb + p['itb_dt'] / 2, bt[0], bt[1])) if bt is not None else np.full(len(tb), 3.7)
    out = dict(t=tb + p['itb_dt'] / 2, RLT=np.full((len(RGRID), len(tb)), np.nan), RLT_max=np.full(len(tb), np.nan),
               r_max=np.full(len(tb), np.nan), rhoT_max=np.full(len(tb), np.nan), Te0=np.full(len(tb), np.nan))
    idx = np.searchsorted(t, np.r_[tb, tb[-1] + p['itb_dt']]) if len(tb) else []
    for j in range(len(tb)):
        a, b = idx[j], idx[j + 1]
        if b - a < 5:
            continue
        te = X[:, a:b].mean(axis=1)
        cen = np.abs(R - rc[j]) < 0.04
        if cen.any():
            out['Te0'][j] = te[cen].mean() / 1e3
        h = (R < rc[j] - 0.03) & (te > 50)
        if h.sum() < 3:
            continue
        Rh, th = R[h], te[h]
        Rm, Tm = 0.5 * (Rh[1:] + Rh[:-1]), 0.5 * (th[1:] + th[:-1])
        dTdR = np.diff(th) / np.diff(Rh)                    # > 0 : Te increases toward the axis (normal)
        rlt = R0 * dTdR / Tm
        rhos = np.sqrt(M_D * Tm * QE) / (QE * btv[j] * R0 / Rm)
        rst = rhos * dTdR / Tm
        rr = rc[j] - Rm
        o = np.argsort(rr)
        out['RLT'][:, j] = np.interp(RGRID, rr[o], rlt[o], left=np.nan, right=np.nan)
        s = (rr > 0.05) & (rr < 0.32)
        if s.any():
            i = np.argmax(np.where(s, rlt, -np.inf))
            out['RLT_max'][j], out['r_max'][j] = rlt[i], rr[i]
            out['rhoT_max'][j] = np.max(np.where(s, rst, -np.inf))
    return out


def smooth_series(t, g, p=DEFAULTS):
    """g on t without NaN, running median over jump_smooth (single collapses removed)."""
    ok = np.isfinite(g)
    if ok.sum() < 2:
        return np.full(len(t), np.nan)
    dt = np.median(np.diff(t))
    return _runmed(np.interp(t, t[ok], g[ok]), max(int(round(p['jump_smooth'] / dt)), 1))


def find_jumps(t, g, paux_fn, p=DEFAULTS):
    """Sudden changes of g (mean over jump_win after - before). Returns list of dict(t, dir, pre, post,
    rel, z, dP [W], rise, at_constant_power, bifurcation)."""
    dt = np.median(np.diff(t)) if len(t) > 1 else p['itb_dt']
    n = max(int(round(p['jump_win'] / dt)), 2)
    ok = np.isfinite(g)
    if ok.sum() < 4 * n:
        return []
    gi = smooth_series(t, g, p)                          # collapses removed
    res = gi - _runmed(gi, 2 * n + 1)
    sig = 1.4826 * np.median(np.abs(res - np.median(res)))
    c = np.cumsum(np.r_[0, gi])
    i = np.arange(n, len(t) - 2 * n)
    pre = (c[i] - c[i - n]) / n
    post = (c[i + n] - c[i]) / n
    later = (c[i + 2 * n] - c[i + n]) / n                 # the new level must persist
    step = post - pre
    z = step / max(sig * np.sqrt(2.0 / n), 1e-12)
    rel = step / np.maximum(np.abs(pre), 1e-6)
    keepon = np.sign(later - pre) == np.sign(step)
    keepon &= np.abs(later - pre) >= p['jump_rel'] * np.abs(pre)
    score = np.where((np.abs(z) >= p['jump_z']) & (np.abs(rel) >= p['jump_rel']) & keepon, np.abs(z), 0)
    keep = []
    for k in np.argsort(-score):
        if score[k] <= 0:
            break
        if all(abs(t[i[k]] - t[i[j]]) >= p['jump_sep'] for j in keep):
            keep.append(k)
    out = []
    for k in sorted(keep):
        tk = float(t[i[k]])
        tg = np.linspace(tk - p['jump_win'], tk + p['jump_win'], 41)
        pw = paux_fn(tg)
        dP = float(pw[tg > tk].mean() - pw[tg < tk].mean())
        # rise time : 10-90 % of the change in the smoothed series around the jump
        a, b = i[k] - n, min(i[k] + 2 * n, len(t) - 1)
        y = (gi[a:b + 1] - pre[k]) / step[k]
        k10 = np.argmax(y >= 0.1)
        k90 = k10 + np.argmax(y[k10:] >= 0.9) if (y[k10:] >= 0.9).any() else len(y) - 1
        rise = float(t[a + k90] - t[a + k10])
        const = bool(abs(dP) < p['dp_step'])
        out.append(dict(t=tk, dir='up' if step[k] > 0 else 'down', pre=float(pre[k]), post=float(post[k]),
                        rel=float(rel[k]), z=float(z[k]), dP=dP, rise=rise, at_constant_power=const,
                        bifurcation=bool(const and rise <= p['jump_rise'])))
    return out


def itb_periods(jumps, t, gs, heat_end, hold=0.1):
    """ITB periods : from each upward jump while gs (smoothed R/L_Te_max) stays above the middle of
    the levels before and after the jump; dips shorter than hold [s] are ignored; ends at heat_end."""
    per = []
    for j in jumps:
        if j['dir'] != 'up' or (per and j['t'] <= per[-1][1]):
            continue
        mid = 0.5 * (j['pre'] + j['post'])
        k = np.searchsorted(t, j['t'])
        end, below = heat_end, None
        while k < len(t) and t[k] < heat_end:
            if gs[k] < mid:
                below = t[k] if below is None else below
                if t[k] - below > hold:
                    end = below
                    break
            else:
                below = None
            k += 1
        if end > j['t']:
            per.append((j['t'], float(end)))
    return per


# ----------------------------------------------------------------- events
def steps(E, w0=0.001, w1=0.005):
    """step(t, R) = mean(Te/base - 1 in [t+w0, t+w1]) - mean(in [t-w1, t-w0]) [%] (inv_scan.steps)."""
    t = E['time']
    dt = np.median(np.diff(t))
    n0, n1 = max(int(round(w0 / dt)), 1), max(int(round(w1 / dt)), 2)
    x = E['norm'] * 100
    c = np.cumsum(np.pad(x, ((0, 0), (1, 0))), axis=1)
    N = x.shape[1]
    idx = np.arange(n1, N - n1)
    post = (c[:, idx + n1 + 1] - c[:, idx + n0]) / (n1 - n0 + 1)
    pre = (c[:, idx - n0 + 1] - c[:, idx - n1]) / (n1 - n0 + 1)
    return t[idx], post - pre


def peaks(score, t, thr, sep=0.010):
    o = np.argsort(-score)
    keep = []
    for i in o:
        if score[i] < thr:
            break
        if all(abs(t[i] - t[j]) >= sep for j in keep):
            keep.append(i)
    return sorted(keep)


def detect_events(E, d, trange, mhd, paux_fn, qs, p=DEFAULTS):
    """ST, INV, GLOBAL and MTE events from the SECE step template (list of dict, sorted by time)."""
    t, S = steps(E)
    m = (t > trange[0] + 0.5) & (t < trange[1] - 0.5)
    t, S = t[m], S[:, m]
    if not len(t):
        return []
    good = ~E['noisy']
    R = E['R']
    rc = center_R(d, t)
    dR = R[:, None] - rc[None, :]
    G = good[:, None]
    cen, hfs, lfs = (np.abs(dR) <= 0.03) & G, (dR <= -0.08) & (dR >= -0.20) & G, (dR >= 0.08) & (dR <= 0.20) & G

    def mmean(mask):
        nn = mask.sum(axis=0)
        return np.where(nn > 0, (S * mask).sum(axis=0) / np.maximum(nn, 1), np.nan)

    def mmin(mask):
        return np.where(mask.any(axis=0), np.where(mask, S, np.inf).min(axis=0), np.nan)
    sc, sh, sl = mmean(cen), mmin(hfs), mmin(lfs)
    ev = []
    st_t = np.array([t[i] for i in peaks(np.nan_to_num(-sc / p['st_cmin']), t, 1.0)])
    for tt in st_t:
        ev.append(dict(type='ST', t=float(tt)))
    inv = np.nan_to_num(np.minimum(sc / p['st_cmin'], np.minimum(-sh / p['inv_smin'], -sl / p['inv_smin'])))
    for i in peaks(inv, t, 1.0):
        prev = st_t[st_t <= t[i]]
        if sc[i] < p['inv_cmin'] or (len(prev) and t[i] - prev.max() < 0.015):     # sawtooth related
            continue
        ev.append(dict(type='INV', t=float(t[i]), center=float(sc[i]), hfs=float(sh[i]), lfs=float(sl[i])))
    Sg = S[good]
    nv = good.sum()
    gpos = (Sg >= p['glob_min']).sum(axis=0) >= 0.8 * nv
    gneg = (Sg <= -p['glob_min']).sum(axis=0) >= 0.8 * nv
    gscore = np.where(gpos | gneg, np.abs(Sg.mean(axis=0)) / p['glob_min'], 0)
    for i in peaks(gscore, t, 1.0, sep=0.02):
        ev.append(dict(type='GLOBAL', t=float(t[i]), mean=float(Sg[:, i].mean())))
    # MTE (mte_scan.py)
    gi = np.where(good)[0]
    Rg = R[gi]
    score = np.zeros(len(t))
    info = [None] * len(t)
    big = (np.abs(Sg) >= p['mte_drop']).sum(axis=0)
    for j in np.where((big >= 2) & (big <= 6))[0]:
        dr = Rg - rc[j]
        s = Sg[:, j]
        c0 = np.abs(dr) <= 0.04
        if c0.any() and np.max(np.abs(s[c0])) > p['mte_quiet']:
            continue
        for side, sg in (('LFS', 1), ('HFS', -1)):
            o = np.where(sg * dr >= p['mte_rmin'])[0]
            o = o[np.argsort(sg * dr[o])]                  # inward -> outward
            if len(o) < 3:
                continue
            neg = s[o] <= -p['mte_drop']
            runs, k = [], 0
            while k < len(o):
                if neg[k]:
                    k2 = k
                    while k2 + 1 < len(o) and neg[k2 + 1]:
                        k2 += 1
                    runs.append((k, k2))
                    k = k2 + 1
                else:
                    k += 1
            if len(runs) != 1:
                continue
            a, b = runs[0]
            if not 1 <= b - a <= 2:                        # 2-3 channels
                continue
            outw = o[b + 1:b + 3]
            if not len(outw) or np.max(s[outw]) < p['mte_rise']:
                continue
            inw = np.r_[np.where(np.abs(dr) < p['mte_rmin'])[0], o[:a]]
            if len(inw) and np.min(s[inw]) <= -p['mte_drop']:
                continue
            sc_ = min(-s[o[a:b + 1]].mean() / p['mte_drop'], np.max(s[outw]) / p['mte_rise'])
            if sc_ > score[j]:
                score[j] = sc_
                info[j] = dict(side=side, r_drop=(float(Rg[o[a]]), float(Rg[o[b]])), drop=float(s[o[a:b + 1]].mean()),
                               r_rise=float(Rg[outw[np.argmax(s[outw])]]), rise=float(np.max(s[outw])))
    for j in peaks(score, t, 1.0):
        t0 = float(t[j])
        prev = st_t[st_t <= t0 + 0.002]
        if len(prev) and 1e3 * (t0 - prev.max()) < 15:
            continue
        if np.any((st_t > t0 - 0.002) & (st_t <= t0 + 0.012)):
            continue
        tg = np.linspace(t0 - 0.05, t0 + 0.05, 21)
        pw = paux_fn(tg)
        if abs(pw[-1] - pw[0]) > p['dp_step']:
            continue
        e = dict(type='MTE', t=t0, score=float(score[j]), rc=float(rc[j]), **info[j])
        e['mc_ratio'] = mhd_ratio_at(mhd, t0)
        e['mhd_ok'] = None if e['mc_ratio'] is None else bool(0.67 <= e['mc_ratio'] <= 1.5)
        if qs is not None:
            iq = int(np.argmin(np.abs(qs['t'] - t0)))
            H, L = qs[2.0]
            rq = L[iq, 0] if e['side'] == 'LFS' else H[iq, 0]
            e['R_q2'] = float(rq) if np.isfinite(rq) else None
        ev.append(e)
    return sorted(ev, key=lambda e: e['t'])


# ----------------------------------------------------------------- windows
def candidate_windows(tg, itb_on, quiet, heat, p=DEFAULTS):
    """Contiguous windows (>= win_min) where itb_on, quiet (fraction over 50 ms >= quiet_frac) and the
    heating is constant (within dp_step of its 0.2 s running median) and > heat_min."""
    if len(tg) < 3:
        return []
    dt = np.median(np.diff(tg))
    nq = min(max(int(round(0.05 / dt)), 1), len(tg))
    qf = np.convolve(quiet.astype(float), np.ones(nq) / nq, mode='same') >= p['quiet_frac']
    hm = _runmed(heat, max(int(round(0.2 / dt)), 3))
    stable = (np.abs(heat - hm) < p['dp_step']) & (heat > p['heat_min'])
    ok = itb_on & qf & stable
    wins = []
    i = 0
    while i < len(ok):
        if ok[i]:
            k = i
            while k + 1 < len(ok) and ok[k + 1]:
                k += 1
            if tg[k] - tg[i] >= p['win_min']:
                wins.append((float(tg[i]), float(tg[k])))
            i = k + 1
        else:
            i += 1
    return wins


def analysis_windows(tg, heat, p=DEFAULTS):
    """Quasi-stationary heating periods (>= win_min) split into pieces of <= win_len."""
    out = []
    for a, b in candidate_windows(tg, np.ones(len(tg), bool), np.ones(len(tg), bool), heat, p):
        n = max(int(np.ceil((b - a) / p['win_len'] - 1e-6)), 1)
        out += [(a + k * (b - a) / n, a + (k + 1) * (b - a) / n) for k in range(n)]
    return out


def window_metrics(r, a, b, p=DEFAULTS):
    """ITB and MHD numbers of the window [a, b] of an analysis r (see analyse) and its class."""
    tg = r['tg']
    m = (tg >= a) & (tg <= b)
    out = dict(t0=a, t1=b, P=float(r['heat'][m].mean() / 1e6) if m.any() else np.nan,
               RLT=np.nan, rhoT=np.nan, itb=float(r['itb_on'][m].mean()) if m.any() else 0.0, jump='')
    g = r['grad']
    if g is not None:
        mg = (g['t'] >= a) & (g['t'] <= b)
        with np.errstate(all='ignore'):
            if mg.any() and np.isfinite(g['RLT_max'][mg]).any():
                out['RLT'] = float(np.nanmean(g['RLT_max'][mg]))
                out['rhoT'] = float(np.nanmean(g['rhoT_max'][mg]))
    js = [j for j in r['jumps'] if a - p['jump_win'] <= j['t'] <= b]
    for cond, lab in ((lambda j: j['dir'] == 'up' and j['bifurcation'], 'bif up'), (lambda j: j['dir'] == 'up', 'up'),
                      (lambda j: j['dir'] == 'down' and j['bifurcation'], 'bif down'), (lambda j: j['dir'] == 'down', 'down')):
        if any(cond(j) for j in js):
            out['jump'] = lab
            break
    meas = r['measured'][m]
    out['measured'] = float(meas.mean()) if m.any() else 0.0
    md = meas & r['mode_on'][m]
    out['mhd'] = float(md.sum() / meas.sum()) if meas.any() else np.nan     # time with a coherent mode
    out['fmode'] = float(np.nanmedian(r['mode_f'][m][md])) if md.any() else np.nan
    mh = r['mhd']
    out['ratio'] = np.nan
    if mh is not None:
        mm = (mh['t'] >= a) & (mh['t'] <= b)
        if mm.any():
            out['ratio'] = float(np.nanmedian(mh['rms'][mm] / mh['floor'][mm]))
    ev = [e for e in r['events'] if a <= e['t'] <= b]
    for t in ('ST', 'MTE', 'INV', 'GLOBAL'):
        out[t] = sum(e['type'] == t for e in ev)
    if out['measured'] < 0.5:
        out['cls'] = 'nomc'
    elif out['itb'] >= 0.5 and out['measured'] >= 0.9 and out['mhd'] <= 0.1:
        out['cls'] = 'cand'
    elif out['itb'] >= 0.5:
        out['cls'] = 'itb_mhd'
    elif out['mhd'] >= 0.3:
        out['cls'] = 'mhd'
    else:
        out['cls'] = ''
    return out


def analyse(d, p=DEFAULTS, trange=None):
    """All metrics of a shot read by read_shot() : dict(pt, ftw, tg, heat, mhd, E, grad, jumps, itb, events,
    windows, kind ('ITB' or 'quiet heated'), qs, notes)."""
    notes = []
    pt, ftw = plasma_window(d)
    if trange is not None:
        if trange[1] <= trange[0]:
            raise ValueError(f't range {trange[0]:.2f} to {trange[1]:.2f} s: "to" must be after "from"')
        p0 = pt
        pt = (max(pt[0], trange[0]), min(pt[1], trange[1]))
        if pt[1] - pt[0] < 0.1:
            raise ValueError(f't range {trange[0]:.2f} to {trange[1]:.2f} s has less than 0.1 s of plasma '
                             f'(plasma {p0[0]:.2f}-{p0[1]:.2f} s)')
        ftw = (max(ftw[0], pt[0]), min(ftw[1], pt[1]))
        if ftw[1] <= ftw[0]:
            ftw = pt
    eq = d.get('eq')
    if eq is not None and d.get('occ_req') is not None and eq.get('occ') != d['occ_req']:
        notes.append(f"equilibrium occurrence {d['occ_req']} not found: EQ_{eq.get('occ')} used")
    if eq is None:
        notes.append('no equilibrium: center at R = 2.473 m, no q surfaces')
    tg = np.arange(pt[0], pt[1], 0.01)
    heat = heating(d, tg)

    def paux_fn(x):
        return heating(d, np.asarray(x, float))
    mhd = mhd_metric(d, ftw, p)
    if mhd is None and d.get('mc') is not None and len(d['mc']['time']) > 1:
        dtp = np.diff(d['mc']['time'])
        fny = 0.5 / np.median(dtp[dtp > 0])
        if p['band'][0] >= 0.98 * fny:                    # band_rms uses up to 0.49 fs
            notes.append(f"Mirnov band {p['band'][0] / 1e3:g}-{p['band'][1] / 1e3:g} kHz above the Nyquist frequency of "
                         f"{d['mc_name']} ({fny / 1e3:.0f} kHz): MHD activity not checked")
        else:
            notes.append(f"no usable {d['mc_name']} data: MHD activity not checked")
    elif mhd is None:
        notes.append(f"no {d['mc_name']} data: MHD activity not checked")
    if mhd is not None:
        for a, b in mhd['overlaps']:
            notes.append(f"{d['mc_name']} acquisition windows overlap at {a:.2f}-{b:.2f} s (time goes back in the data): "
                         f"the earlier window is used there")
    if mhd is not None and mhd['band'][1] < p['band'][1] - 1:
        notes.append(f"{d['mc_name']} sampled at {2 * mhd['band'][1] / 0.98 / 1e3:.0f} kHz: band cut at {mhd['band'][1] / 1e3:.1f} kHz")
    E = prep_ece(d.get('sece'), pt)
    qs = q_surfaces(d.get('eq'))
    if E is None:
        notes.append('no valid SECE channel: no ITB metrics or events')
        grad, jumps, events = None, [], []
    else:
        grad = gradient_metrics(E, d, pt, p)
        jumps = [j for j in find_jumps(grad['t'], grad['RLT_max'], paux_fn, p)       # heated flat-top only
                 if ftw[0] + p['jump_win'] <= j['t'] <= ftw[1] - p['jump_win']
                 and paux_fn([j['t'] + p['jump_win']])[0] > p['heat_min']]
        for j in jumps:                                    # radius of the largest change on the R/L_Te grid
            w = (grad['t'] > j['t'] - p['jump_win']) & (grad['t'] < j['t'])
            v = (grad['t'] > j['t']) & (grad['t'] < j['t'] + p['jump_win'])
            with np.errstate(all='ignore'):
                ch = np.nanmean(grad['RLT'][:, v], axis=1) - np.nanmean(grad['RLT'][:, w], axis=1)
            j['r_change'] = float(RGRID[int(np.nanargmax(np.abs(ch)))]) if np.isfinite(ch).any() else None
        events = detect_events(E, d, pt, mhd, paux_fn, qs, p)
    hot = tg[heat > p['heat_min']]
    heat_end = float(hot[-1]) if len(hot) else pt[1]
    itb = itb_periods(jumps, grad['t'], smooth_series(grad['t'], grad['RLT_max'], p), heat_end) if grad is not None else []
    itb_on = np.zeros(len(tg), bool)
    for a, b in itb:
        itb_on |= (tg >= a) & (tg <= b)
    _, measured = mhd_quiet_on(mhd, tg, p['mhd_thr'])
    mode, mode_f, mok = mode_on(mhd, tg)            # MHD = a well-defined coherent peak in the Mirnov spectrum
    measured &= mok
    mode &= measured
    quiet = measured & ~mode
    if mhd is not None and (~measured[(tg >= ftw[0]) & (tg <= ftw[1])]).any():
        notes.append(f"{d['mc_name']} has acquisition gaps in the flat-top: MHD not measured there (no window)")
    windows = candidate_windows(tg, itb_on, quiet, heat, p)
    kind = 'ITB'
    if not itb:
        windows = candidate_windows(tg, np.ones(len(tg), bool), quiet, heat, p)
        kind = 'quiet heated'
        notes.append('no gradient jump found: quiet heated windows listed instead of ITB windows')
    r = dict(pt=pt, ftw=ftw, tg=tg, heat=heat, mhd=mhd, measured=measured, quiet=quiet, itb_on=itb_on, E=E, grad=grad,
             jumps=jumps, itb=itb, events=events, windows=windows, kind=kind, qs=qs, notes=notes, params=dict(p),
             mode_on=mode, mode_f=mode_f)
    r['awin'] = [window_metrics(r, a, b, p) for a, b in analysis_windows(tg, heat, p)]
    return r
