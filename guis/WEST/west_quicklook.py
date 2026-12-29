#!/usr/bin/env python
"""Between-shot quick-look of a WEST shot : is there an MHD-free (weak) ITB phase, and are there
mesoscopic transport events in it?  Metrics in west_ece_metrics.py; data through west_io.py
(fluctana westdata : hdf5 file, or IMAS with imas_west on altair).

outputs (default figs/quicklook/{shot}/ next to this file) :
  timeline_{shot}.png        whole plasma : (a) Ip, LH / IC / EC power (those used), P_rad, ne  (b) q0 and the shear
                             at q = 2  (c) Mirnov spectrogram (0-20 kHz, acquisition gaps blank; red dots = coherent
                             peaks (MHD) at their frequency)  (d) HFS R/L_Te max (0.05 < r < 0.32 m) with
                             the transport events as open markers in rows on top (MTE, INV, GLOBAL; not ST)  (e) SECE Te.
                             ITB periods and windows : in the text summary (and the GUI lists)
  window_{shot}_{t0}-{t1}.png  each analysed segment (<= --seg s) in the style of exp_west_avalanche.py :
                             heating / Ip / ne, Mirnov spectrogram, ECE stack (Te/base - 1, 1 % = --ece-scale cm; FECE if it
                             covers the segment, otherwise SECE) with the center, q = 1, 1.5, 2 and the events
  quicklook_{shot}.txt / .json  summary : notes, MHD, gradient jumps, ITB periods, candidate windows, events

usage
  python west_quicklook.py 65427
  python west_quicklook.py 65427 --trange 4 12 --mode-peak 20 --seg 0.5 --fece off
  python west_quicklook.py 65427 --cache          (keep the data read from IMAS in data/quicklook_cache/)
Compare with fluctana's check_west_plasma_control.py (time traces) and exp_west_avalanche.py (window).
"""
import argparse
import json
import os
import pickle
import time

import numpy as np
import matplotlib

import west_ece_metrics as em
import west_io as wio

BASE = os.path.dirname(os.path.abspath(__file__))     # data/ and figs/ next to this file
EV_STYLE = {'ST': ('0.55', '|'), 'MTE': ('tab:purple', 'v'), 'INV': ('tab:green', 'v'), 'GLOBAL': ('tab:brown', 'v')}
QLEV = ((1.0, 'r'), (1.5, 'darkorange'), (2.0, 'b'))


# ----------------------------------------------------------------- data
def missing(d):
    """Parts of a read that are missing (a read right after the shot can be partial) : list of names."""
    out = [k for k, name in (('sece', 'SECE'), ('mc', d.get('mc_name', 'Mirnov'))) if d.get(k) is None]
    eq = d.get('eq')
    if eq is None:
        out.append('equilibrium')
    elif d.get('occ_req') is not None and eq.get('occ') != d['occ_req']:
        out.append(f"EQ_{d['occ_req']}")
    return out


def load(shot, cache=False, mc='MC06', occ=1):
    """Data of the shot (em.read_shot); with cache, reuse / keep it in data/quicklook_cache.
    d['cache'] : None (read now), 'saved', 'not saved (... missing)' or 'reused'. A partial read is
    not kept, so that a later Load reads the complete data."""
    fn = os.path.join(BASE, 'data', 'quicklook_cache', f'{shot}_{mc}_eq{occ}.pkl')
    if cache and os.path.exists(fn):
        print(f'data from the cache {fn}')
        with open(fn, 'rb') as fh:
            d = pickle.load(fh)
        d['cache'] = 'reused'
        if 'fece_cov' not in d:                    # cached before the FECE coverage was read
            d['fece_cov'] = wio.fece_coverage(shot)
        return d
    print(f'reading #{shot} (west_io: hdf5 file or IMAS) ...')
    t0 = time.time()
    d = em.read_shot(shot, mc=mc, occ=occ)
    print(f'read in {time.time() - t0:.1f} s')
    d['cache'] = None
    if cache:
        miss = missing(d)
        if miss:
            d['cache'] = f"not saved ({', '.join(miss)} missing)"
        else:
            os.makedirs(os.path.dirname(fn), exist_ok=True)
            with open(fn, 'wb') as fh:
                pickle.dump(d, fh)
            d['cache'] = 'saved'
        print(f"cache: {d['cache']}")
    return d


def segments(windows, events, seg, max_figs):
    """Segments (<= seg s) of the candidate windows; those with more MTE (then more events) first,
    at most max_figs; returned in time order."""
    out = []
    for a, b in windows:
        n = max(int(np.ceil((b - a) / seg - 1e-6)), 1)
        for k in range(n):
            out.append((a + k * (b - a) / n, a + (k + 1) * (b - a) / n))

    def rank(s):
        ev = [e for e in events if s[0] <= e['t'] <= s[1]]
        return (-sum(e['type'] == 'MTE' for e in ev), -sum(e['type'] in ('INV', 'GLOBAL') for e in ev), s[0])
    return sorted(sorted(out, key=rank)[:max_figs])


# ----------------------------------------------------------------- figures
def new_figure(size):
    """A Figure with an Agg canvas (no pyplot : usable in a worker thread of the GUI)."""
    from matplotlib.figure import Figure
    from matplotlib.backends.backend_agg import FigureCanvasAgg
    fig = Figure(figsize=size)
    FigureCanvasAgg(fig)
    return fig


def spectrogram_segments(mc, tr=None, fmax=50e3, df=100.0, chunk=2 ** 22):
    """Spectrogram (log10 power) of each contiguous Mirnov segment (em.mc_segments) inside tr :
    list of (t [nt], f [nf], P [nf, nt]); frequency step about df, rows above fmax dropped."""
    from scipy import signal as sg
    if mc is None:
        return []
    t, x = mc['time'], np.nan_to_num(mc['data'][0])
    out = []
    for a, b in em.mc_segments(t):
        if tr is not None:
            a, b = a + int(np.searchsorted(t[a:b], tr[0])), a + int(np.searchsorted(t[a:b], tr[1], side='right'))
        if b - a < 256:
            continue
        fs = 1 / np.median(np.diff(t[a:b]))
        nps = int(2 ** np.round(np.log2(max(fs / df, 64))))
        if b - a < 2 * nps:
            continue
        T, P = [], []
        for c in range(a, b, chunk):                     # chunks : bounded memory for MHz sampling
            seg = x[c:min(c + chunk + nps, b)]
            if len(seg) < 2 * nps:
                continue
            f, ts, p = sg.spectrogram(seg - seg.mean(), fs=fs, nperseg=nps, noverlap=nps // 2, window='hann')
            keep = f <= fmax
            T.append(t[c] + ts)
            P.append(np.log10(p[keep] + 1e-30))
            fk = f[keep]
        if T:
            out.append((np.concatenate(T), fk, np.concatenate(P, axis=1)))
    return out


def draw_spectrogram(ax, segs, ylim=(0, 20)):
    """Segments of spectrogram_segments on ax (kHz), one colour scale for all; gaps left blank."""
    if not segs:
        return False
    allp = np.concatenate([p.ravel() for _, _, p in segs])
    vmin, vmax = np.percentile(allp, 30), np.percentile(allp, 99.9)
    for ts, f, p in segs:
        dt = ts[1] - ts[0] if len(ts) > 1 else 0.01
        ax.imshow(p, extent=(ts[0] - dt / 2, ts[-1] + dt / 2, f[0] / 1e3, f[-1] / 1e3), origin='lower', aspect='auto',
                  vmin=vmin, vmax=vmax, interpolation='none', cmap='viridis')
    ax.set_ylim(*ylim)
    return True


def _mode_dots(ax, m, tr=None):
    """Frequency of the detected coherent peaks (red dots) on a spectrogram axis [kHz]; True if any."""
    with np.errstate(invalid='ignore'):
        k = m['mode_peak'] >= m['mode_thr']
    if tr is not None:
        k &= (m['mode_t'] >= tr[0]) & (m['mode_t'] <= tr[1])
    ax.plot(m['mode_t'][k], m['mode_f'][k] / 1e3, '.', color='r', ms=2.5, label='coherent peak' if k.any() else None)
    return bool(k.any())


EV_ROW = {'MTE': 0.95, 'INV': 0.90, 'GLOBAL': 0.85}     # marker rows (axes fraction) on the R/L_Te panel (no ST)


def _event_marks(ax, events):
    """Transport events as open markers in one row per type at the top of ax (x : time, y : axes fraction),
    so that close events stay visible; returns legend handles with the counts."""
    tf = ax.get_xaxis_transform()
    hs = []
    for typ in EV_ROW:
        ts = [e['t'] for e in events if e['type'] == typ]
        if not ts:
            continue
        col, mk = EV_STYLE[typ]
        kw = dict(ms=7, mew=1.0, alpha=0.6) if mk == '|' else dict(ms=6, mew=1.1, mfc='none', mec=col, alpha=0.85)
        h, = ax.plot(ts, [EV_ROW[typ]] * len(ts), ls='', marker=mk, color=col, transform=tf, clip_on=False,
                     label=f'{typ} ({len(ts)})', **kw)
        hs.append(h)
    return hs


def _heating_panel(ax, d, tr):
    def cut(sig, scale):
        if sig is None:
            return None
        t, x = sig
        m = (t >= tr[0]) & (t <= tr[1])
        return (t[m], x[m] * scale) if m.any() else None
    for key, col, lab, sc in (('ip', 'k', 'Ip [100 kA]', 10.0), ('lh', 'r', 'LH [MW]', 1e-6), ('ic', 'm', 'ICRH [MW]', 1e-6),
                              ('ec', 'orange', 'ECRH [MW]', 1e-6), ('prad', 'g', 'Prad core [MW]', 1e-6), ('ne', 'c', 'ne [1e19]', 1e-19)):
        s = cut(d.get(key), sc)
        if s is not None and (key in ('ip', 'ne', 'prad') or np.nanmax(s[1]) > 0.05):
            ax.plot(*s, color=col, lw=1, label=lab)
    ax.set_ylim(bottom=0)
    ax.margins(y=0.3)
    ax.legend(fontsize=8, ncol=6, loc='upper left', frameon=False)


def fig_timeline(d, r, fname=None, fig=None):
    """Whole-plasma figure (into fig if given, saved to fname if given); returns (fig, axes)."""
    shot, pt = d['shot'], r['pt']
    fig = fig if fig is not None else new_figure((15, 13))
    fig.clear()
    ax = fig.subplots(5, 1, sharex=True, gridspec_kw=dict(hspace=0.06, height_ratios=[1, 0.8, 1, 1.3, 1.2]))
    a_h, a_q, a_sp, a_g, a_te = ax          # heating | q0, shear | spectrogram | R/L_Te | Te
    _heating_panel(a_h, d, pt)
    a_h.set_title(f'WEST #{shot}   quick-look', fontsize=11)
    # (b) q0 and the magnetic shear at q = 2
    eq = d.get('eq')
    if eq is not None:
        occ = eq.get('occ', '?')
        if 'q_axis_t' in eq:
            a_q.plot(*eq['q_axis_t'], color='tab:purple', lw=1.2, label=f'q0 (EQ_{occ})')
        a_q.set_ylim(0, 4)
        a_q.set_ylabel('q0', color='tab:purple')
        a_q.legend(fontsize=8, loc='upper left')
        if 'shear_q2_t' in eq:
            a4 = a_q.twinx()
            a4.plot(*eq['shear_q2_t'], color='tab:blue', lw=1.2)
            a4.set_ylim(-0.5, 2.5)
            a4.set_ylabel('shear at q=2', color='tab:blue')
    # (c) Mirnov spectrogram (gaps blank) with the coherent peaks (MHD active) as red dots at their frequency
    if draw_spectrogram(a_sp, spectrogram_segments(d.get('mc'))):
        if r['mhd'] is not None and _mode_dots(a_sp, r['mhd']):
            a_sp.legend(fontsize=8, loc='upper right', framealpha=0.8)
        a_sp.set_ylabel(f"{d['mc_name']} [kHz]")
    else:
        a_sp.text(0.5, 0.5, f"no {d['mc_name']} data", transform=a_sp.transAxes, ha='center')
    # (d) gradient : maximum of the HFS R/L_Te, with the transport events as marker rows on top
    g = r['grad']
    if g is not None:
        a_g.plot(g['t'], g['RLT_max'], 'k', lw=1.6)
        x = g['RLT_max']
        # top of the trace (single spikes up to 1.3 x the 99.5 percentile), then room for the event rows
        top = min(np.nanmax(x), 1.3 * np.nanpercentile(x, 99.5)) if np.isfinite(x).any() else 20
        a_g.set_ylim(0, top * 1.3)
        a_g.set_ylabel('HFS R/L_Te max\n(0.05 < r < 0.32 m)')
        if _event_marks(a_g, r['events']):
            a_g.legend(fontsize=8, loc='lower right', ncol=4, framealpha=0.8)
    # (e) Te, with the time segments of the fast ECE (FECE, acquired in pieces) as a bar along the top
    for k, (s0, s1) in enumerate(d.get('fece_cov') or []):
        a_te.axvspan(s0, s1, ymin=0.95, ymax=1.0, color='tab:orange', alpha=0.8, lw=0, label='FECE' if k == 0 else None)
    E = r['E']
    if E is not None:
        tq = E['time']
        rc = em.center_R(d, tq)
        for dr, col, lab in ((0.0, 'k', 'center'), (-0.10, 'tab:blue', 'HFS r = 0.10 m'), (-0.20, 'tab:cyan', 'HFS r = 0.20 m')):
            i = int(np.argmin(np.abs(E['R'] - (np.nanmedian(rc) + dr))))
            a_te.plot(tq[::4], E['data'][i, ::4] / 1e3, color=col, lw=0.6, label=f"{lab} ({E['clist'][i]})")
        a_te.set_ylim(0, a_te.get_ylim()[1] * (1.08 if d.get('fece_cov') else 1))   # room for the FECE bar
        a_te.set_ylabel('SECE Te [keV]')
    if a_te.get_legend_handles_labels()[0]:
        a_te.legend(fontsize=8, loc='lower left', ncol=7, framealpha=0.8)
    a_te.set_xlim(pt)
    a_te.set_xlabel('Time [s]')
    if fname:
        fig.savefig(fname, dpi=80, bbox_inches='tight')
    return fig, ax


FECE_BAND = (0.0, 6e3)        # [Hz] default band of the FECE traces


def _fece_segment(shot, tr, Rrange, band=FECE_BAND):
    """FECE (band-filtered signal) / base - 1 if FECE covers tr without gap, else None
    (as exp_west_avalanche.py : base = 0-10 Hz of the segment; band (0, 6 kHz) : 0-6 kHz low-pass;
    band (lo, hi) with lo > 10 Hz : only lo-hi kHz fluctuations), decimated to max(20 kHz, 4 x hi).
    data : the hi low-passed signal (t_e_voltage) for the Te change of a range (fig_range)."""
    F = wio.channels(shot, ['FECE01-25'], (tr[0], tr[1]))
    if F is None or F['time'][0] > tr[0] + 1e-3 or F['time'][-1] < tr[1] - 1e-3:
        return None
    t = F['time']
    fs = 1 / np.median(np.diff(t))
    if np.max(np.diff(t)) > 2 / fs:
        return None
    keep = [i for i, rr in enumerate(F['rpos']) if Rrange[0] <= rr <= Rrange[1] and np.isfinite(F['data'][i]).all()]
    if not keep:
        return None
    lo, hi = band
    dec = max(int(fs / max(20e3, 4 * hi)), 1)
    f = np.fft.rfftfreq(len(t), 1 / fs)
    norm, data = [], []
    for x in F['data'][keep]:                     # one channel at a time (1 MHz : 10^6 samples per second)
        X = np.fft.rfft(x)

        def lp(fc):
            return np.fft.irfft(np.where(f <= fc, X, 0), n=len(x))
        base, sig = lp(10.0), lp(hi)
        low = base if lo <= 10.0 else lp(lo)
        ok = np.abs(base) > 1e-9
        norm.append(np.where(ok, (sig - low) / np.where(ok, base, 1), 0)[::dec])
        data.append(sig[::dec])
    R = np.asarray(F['rpos'])[keep]
    o = np.argsort(R)
    return dict(time=t[::dec], R=R[o], norm=np.array(norm)[o], data=np.array(data)[o],
                clist=[F['clist'][keep[i]] for i in o], name='FECE', band=(lo, hi), noisy=np.zeros(len(keep), bool))


def fig_window(d, r, tr, fname=None, fece='auto', fig=None, scale=0.4, fece_band=FECE_BAND):
    """Window figure in the style of exp_west_avalanche.py (into fig if given, saved to fname if given);
    returns the ECE traces drawn (dict, name 'FECE' or 'SECE'; FECE in fece_band [Hz] if it covers tr)."""
    shot = d['shot']
    fig = fig if fig is not None else new_figure((12, 12))
    fig.clear()
    ax = fig.subplots(3, 1, sharex=True, gridspec_kw=dict(hspace=0.08, height_ratios=[1, 1.2, 4]))
    _heating_panel(ax[0], d, (tr[0] - 0.05, tr[1] + 0.05))
    # Mirnov spectrogram
    if draw_spectrogram(ax[1], spectrogram_segments(d.get('mc'), tr)):
        if r['mhd'] is not None and _mode_dots(ax[1], r['mhd'], tr):
            ax[1].legend(fontsize=8, loc='upper right', framealpha=0.8)
        ax[1].set_xlim(tr)
    else:
        ax[1].text(0.5, 0.5, f"no {d['mc_name']} data in this segment", transform=ax[1].transAxes, ha='center')
    ax[1].set_ylabel(f"{d['mc_name']} [kHz]")
    # ECE stack
    E = r['E']
    S = None
    if fece != 'off':
        try:
            S = _fece_segment(shot, tr, (E['R'].min() - 0.01, E['R'].max() + 0.01), fece_band)
        except Exception as e:                     # FECE read error : SECE
            print(f'  FECE not used ({e})')
    if S is None:
        mm = (E['time'] >= tr[0]) & (E['time'] <= tr[1])
        S = dict(time=E['time'][mm], R=E['R'], norm=E['norm'][:, mm], clist=E['clist'], name='SECE', noisy=E['noisy'])
    for i in range(len(S['R'])):
        col = '0.6' if S.get('noisy') is not None and S['noisy'][i] else 'k'
        ax[2].plot(S['time'], 100 * scale * S['norm'][i] + S['R'][i] * 100, color=col, lw=0.6)   # 1 % = scale cm
        ax[2].text(tr[0], S['R'][i] * 100, ' ' + S['clist'][i], fontsize=7, color='r', va='bottom')
    tw = np.linspace(tr[0], tr[1], 200)
    ax[2].plot(tw, em.center_R(d, tw) * 100, 'm--', lw=1.5, label='center')
    qs = r['qs']
    if qs is not None:
        mq = (qs['t'] >= tr[0] - 0.1) & (qs['t'] <= tr[1] + 0.1)
        for lv, col in QLEV:
            H, L = qs[lv]
            for k, ls in ((0, '-'), (1, ':')):
                ax[2].plot(qs['t'][mq], H[mq, k] * 100, color=col, ls=ls, lw=2, alpha=0.8, label=f'q = {lv:g}' if k == 0 else None)
                ax[2].plot(qs['t'][mq], L[mq, k] * 100, color=col, ls=ls, lw=2, alpha=0.8)
    for e in r['events']:
        if tr[0] <= e['t'] <= tr[1]:
            col = EV_STYLE[e['type']][0]
            ax[2].axvline(e['t'], color=col, lw=0.8 if e['type'] == 'ST' else 1.4, alpha=0.4 if e['type'] == 'ST' else 0.8)
            if e['type'] == 'MTE':
                ax[2].plot([e['t']] * 2, [e['r_drop'][0] * 100, e['r_drop'][1] * 100], color=col, lw=5, alpha=0.6)
    for typ, (col, _) in EV_STYLE.items():
        ax[2].plot([], [], color=col, lw=1.4, label=typ)
    ax[2].set_xlim(tr)
    ax[2].set_ylim(S['R'].min() * 100 - 2, S['R'].max() * 100 + 2)
    what = 'Te/base - 1' if S['name'] == 'SECE' else f"{_band_text(S['band'])} / base" + (' - 1' if S['band'][0] <= 10 else '')
    ax[2].set_ylabel(f"{S['name']} R [cm]  ({what}, 1 % = {scale:g} cm)")
    ax[2].set_xlabel('Time [s]')
    ax[2].legend(fontsize=9, loc='upper right', ncol=4, framealpha=0.8)
    ev = [e for e in r['events'] if tr[0] <= e['t'] <= tr[1]]
    cnt = ', '.join(f"{k} {sum(e['type'] == k for e in ev)}" for k in EV_STYLE)
    ax[0].set_title(f'WEST #{shot}  {tr[0]:.3f}-{tr[1]:.3f} s   {S["name"]}   ({cnt})', fontsize=11)
    if fname:
        fig.savefig(fname, dpi=80, bbox_inches='tight')
    return S


def _band_text(band):
    return f'{band[0] / 1e3:g}-{band[1] / 1e3:g} kHz'


def fig_event(d, r, e, fname=None, fig=None, half=0.05, scale=0.4):
    """One event : SECE stack +-half [s] (left), radial profile of the Te step at the event (right top),
    Mirnov band rms with the before / after windows of the MHD check (right bottom)."""
    E, t0 = r['E'], e['t']
    fig = fig if fig is not None else new_figure((14, 9))
    fig.clear()
    gs = fig.add_gridspec(2, 2, width_ratios=[1.6, 1], hspace=0.3, wspace=0.25)
    a0, a1, a2 = fig.add_subplot(gs[:, 0]), fig.add_subplot(gs[0, 1]), fig.add_subplot(gs[1, 1])
    m = (E['time'] >= t0 - half) & (E['time'] <= t0 + half)
    for i in range(len(E['R'])):
        col = '0.6' if E['noisy'][i] else 'k'
        a0.plot(E['time'][m], 100 * scale * E['norm'][i, m] + E['R'][i] * 100, color=col, lw=0.8)
        a0.text(t0 - half, E['R'][i] * 100, ' ' + E['clist'][i], fontsize=7, color='r', va='bottom')
    a0.axvline(t0, color=EV_STYLE[e['type']][0], lw=1.5)
    rc = float(em.center_R(d, [t0])[0])
    a0.axhline(rc * 100, color='m', ls='--', lw=1, label='center')
    qs = r['qs']
    rq = {}
    if qs is not None:
        iq = int(np.argmin(np.abs(qs['t'] - t0)))
        for lv, col in QLEV:
            H, L = qs[lv]
            rq[lv] = (H[iq, 0], L[iq, 0])
            for k, x in enumerate(rq[lv]):
                if np.isfinite(x):
                    a0.axhline(x * 100, color=col, lw=1.2, alpha=0.7, label=f'q = {lv:g}' if k == 0 else None)
    if e['type'] == 'MTE':
        a0.plot([t0] * 2, [e['r_drop'][0] * 100, e['r_drop'][1] * 100], color=EV_STYLE['MTE'][0], lw=6, alpha=0.6)
    a0.set_xlim(t0 - half, t0 + half)
    a0.set_ylim(E['R'].min() * 100 - 2, E['R'].max() * 100 + 2)
    a0.set_xlabel('Time [s]')
    a0.set_ylabel(f'SECE R [cm]  (Te/base - 1, 1 % = {scale:g} cm)')
    a0.legend(fontsize=8, loc='upper right', framealpha=0.8)
    # radial profile of the step (mean 1-5 ms after - before) at the event
    sub = dict(time=E['time'][m], norm=E['norm'][:, m])
    if m.sum() > 20:
        ts, S = em.steps(sub)
        j = int(np.argmin(np.abs(ts - t0)))
        good = ~E['noisy']
        a1.plot(E['R'][good] * 100, S[good, j], 'ko-', ms=4, lw=1, label='step [%]')
        if (~good).any():
            a1.plot(E['R'][~good] * 100, S[~good, j], 'o', color='0.6', ms=4, label='noisy channel')
    a1.axhline(0, color='0.5', lw=0.6)
    a1.axvline(rc * 100, color='m', ls='--', lw=1)
    for lv, col in QLEV:
        for x in rq.get(lv, ()):
            if np.isfinite(x):
                a1.axvline(x * 100, color=col, lw=1, alpha=0.7)
    a1.set_xlabel('R [cm]')
    a1.set_ylabel('Te step at the event [%]')
    a1.set_title('step = mean(1-5 ms after) - mean(1-5 ms before)', fontsize=9)
    a1.legend(fontsize=8)
    # Mirnov band rms
    mh = r['mhd']
    if mh is not None:
        mm = (mh['t'] >= t0 - half) & (mh['t'] <= t0 + half)
        a2.plot(mh['t'][mm], mh['rms'][mm], 'k', lw=0.8)
        a2.plot(mh['t'][mm], mh['floor'][mm] * mh['thr'], 'r--', lw=0.8, label=f"x{mh['thr']:g} floor")
        a2.axvspan(t0 - 0.010, t0 - 0.001, color='tab:blue', alpha=0.2, label='before')
        a2.axvspan(t0 + 0.001, t0 + 0.010, color='tab:orange', alpha=0.2, label='after')
        rat = em.mhd_ratio_at(mh, t0)
        a2.set_title(f"{d['mc_name']} rms {mh['band'][0] / 1e3:g}-{mh['band'][1] / 1e3:.0f} kHz"
                     + (f"   after / before = {rat:.2f}" if rat is not None else '   (no data)'), fontsize=9)
        a2.set_xlim(t0 - half, t0 + half)
        a2.legend(fontsize=8)
    else:
        a2.text(0.5, 0.5, 'no Mirnov data', transform=a2.transAxes, ha='center')
    a2.set_xlabel('Time [s]')
    info = ', '.join(f'{k} {v:.3f}' if isinstance(v, float) else f'{k} {v}' for k, v in e.items()
                     if k not in ('type', 't') and v is not None and not isinstance(v, (tuple, list)))
    fig.suptitle(f"WEST #{d['shot']}  {e['type']} at {t0:.4f} s   {info}", fontsize=10)
    if fname:
        fig.savefig(fname, dpi=80, bbox_inches='tight')
    return fig


def fig_range(d, r, tr, fname=None, fig=None, frac=0.1, scale=0.4, E=None):
    """Te change over a range chosen by hand : SECE Te / mean(first frac of tr) - 1 (left; the raw Te, so the
    slow change is kept, unlike the event stacks of Te / 10 Hz trend - 1), radial profile of
    mean(last frac) / mean(first frac) - 1 (right top), Mirnov band rms first / last (right bottom).
    E : the FECE traces of the Window figure (fig_window, 'data' : low-passed t_e_voltage), default the SECE."""
    E = E if E is not None else r['E']
    name = E.get('name', 'SECE')
    sig = 'Te' if name == 'SECE' else f"FECE (0-{E['band'][1] / 1e3:g} kHz)"
    a, b = max(tr[0], E['time'][0]), min(tr[1], E['time'][-1])
    if b - a < 0.002:
        raise ValueError(f'{tr[0]:.3f}-{tr[1]:.3f} s is outside the {name} data '
                         f'({E["time"][0]:.2f}-{E["time"][-1]:.2f} s)')
    L = frac * (b - a)
    first, last = (a, a + L), (b - L, b)
    t = E['time']
    m = (t >= a) & (t <= b)
    m0, m1 = (t >= first[0]) & (t <= first[1]), (t >= last[0]) & (t <= last[1])
    if m0.sum() < 3 or m1.sum() < 3:
        raise ValueError(f'range too short: {100 * frac:g} % of it holds < 3 {name} samples')
    ref = E['data'][:, m0].mean(axis=1)
    rel = E['data'][:, m] / ref[:, None] - 1                  # Te / Te(first) - 1
    dte = 100 * (E['data'][:, m1].mean(axis=1) / ref - 1)     # [%]
    fig = fig if fig is not None else new_figure((14, 9))
    fig.clear()
    gs = fig.add_gridspec(2, 2, width_ratios=[1.6, 1], hspace=0.3, wspace=0.25)
    a0, a1, a2 = fig.add_subplot(gs[:, 0]), fig.add_subplot(gs[0, 1]), fig.add_subplot(gs[1, 1])
    for i in range(len(E['R'])):
        col = '0.6' if E['noisy'][i] else 'k'
        a0.plot(t[m], 100 * scale * rel[i] + E['R'][i] * 100, color=col, lw=0.8)
        a0.text(a, E['R'][i] * 100, ' ' + E['clist'][i], fontsize=7, color='r', va='bottom')
    tm = 0.5 * (a + b)
    tw = np.linspace(a, b, 200)
    a0.plot(tw, em.center_R(d, tw) * 100, 'm--', lw=1, label='center')
    qs = r['qs']
    rq = {}
    if qs is not None:
        iq = int(np.argmin(np.abs(qs['t'] - tm)))
        for lv, col in QLEV:
            H, L_ = qs[lv]
            rq[lv] = (H[iq, 0], L_[iq, 0])
            for k, x in enumerate(rq[lv]):
                if np.isfinite(x):
                    a0.axhline(x * 100, color=col, lw=1.2, alpha=0.7, label=f'q = {lv:g}' if k == 0 else None)
    for (s0, s1), col, lab in ((first, 'tab:blue', f'first {100 * frac:g} %'), (last, 'tab:orange', f'last {100 * frac:g} %')):
        for ax in (a0, a2):
            ax.axvspan(s0, s1, color=col, alpha=0.2, label=lab if ax is a0 else None)
    ev = [e for e in r['events'] if a <= e['t'] <= b]
    for e in ev:
        a0.axvline(e['t'], color=EV_STYLE[e['type']][0], lw=0.8 if e['type'] == 'ST' else 1.2,
                   alpha=0.4 if e['type'] == 'ST' else 0.8)
    a0.set_xlim(a, b)
    a0.set_ylim(E['R'].min() * 100 - 2, E['R'].max() * 100 + 2)
    a0.set_xlabel('Time [s]')
    a0.set_ylabel(f'{name} R [cm]  ({sig} / first - 1, 1 % = {scale:g} cm)')
    a0.legend(fontsize=8, loc='upper right', framealpha=0.8)
    # radial profile of the change
    rc = float(em.center_R(d, [tm])[0])
    good = ~E['noisy']
    a1.plot(E['R'][good] * 100, dte[good], 'ko-', ms=4, lw=1, label=f'{name} change [%]')
    if (~good).any():
        a1.plot(E['R'][~good] * 100, dte[~good], 'o', color='0.6', ms=4, label='noisy channel')
    a1.axhline(0, color='0.5', lw=0.6)
    a1.axvline(rc * 100, color='m', ls='--', lw=1)
    for lv, col in QLEV:
        for x in rq.get(lv, ()):
            if np.isfinite(x):
                a1.axvline(x * 100, color=col, lw=1, alpha=0.7)
    a1.set_xlabel('R [cm]')
    a1.set_ylabel(f'{sig} change [%]')
    a1.set_title(f'mean(last {100 * frac:g} %) / mean(first {100 * frac:g} %) - 1', fontsize=9)
    a1.legend(fontsize=8)
    # Mirnov band rms
    mh = r['mhd']
    if mh is not None:
        mm = (mh['t'] >= a) & (mh['t'] <= b)
        a2.plot(mh['t'][mm], mh['rms'][mm], 'k', lw=0.8)
        a2.plot(mh['t'][mm], mh['floor'][mm] * mh['thr'], 'r--', lw=0.8, label=f"x{mh['thr']:g} floor")
        r0 = mh['rms'][(mh['t'] >= first[0]) & (mh['t'] <= first[1])]
        r1 = mh['rms'][(mh['t'] >= last[0]) & (mh['t'] <= last[1])]
        rat = (np.nanmean(r1) / np.nanmean(r0) if np.isfinite(r0).any() and np.isfinite(r1).any()
               and np.nanmean(r0) > 0 else None)
        a2.set_title(f"{d['mc_name']} rms {mh['band'][0] / 1e3:g}-{mh['band'][1] / 1e3:.0f} kHz"
                     + (f"   last / first = {rat:.2f}" if rat is not None else '   (no data in first / last)'), fontsize=9)
        a2.set_xlim(a, b)
        a2.legend(fontsize=8)
    else:
        a2.text(0.5, 0.5, 'no Mirnov data', transform=a2.transAxes, ha='center')
    a2.set_xlabel('Time [s]')
    cnt = ', '.join(f"{k} {sum(e['type'] == k for e in ev)}" for k in EV_STYLE)
    fig.suptitle(f"WEST #{d['shot']}  range {a:.4f}-{b:.4f} s  {name}  (first / last {1e3 * L:.1f} ms)   events: {cnt}",
                 fontsize=10)
    if fname:
        fig.savefig(fname, dpi=80, bbox_inches='tight')
    return fig


# ----------------------------------------------------------------- summary
def mode_text(w):
    """MHD of an analysis window : '85 (2.8)' = coherent mode 85 % of the time at 2.8 kHz; 'n/a' without Mirnov."""
    if w['measured'] < 0.5 or not np.isfinite(w['mhd']):
        return 'n/a'
    return f"{100 * w['mhd']:.0f}" + (f" ({w['fmode'] / 1e3:.1f})" if np.isfinite(w['fmode']) else '')


def summary(d, r, figs):
    shot, pt, ftw = d['shot'], r['pt'], r['ftw']
    L = [f'WEST #{shot} quick-look', f'plasma {pt[0]:.2f}-{pt[1]:.2f} s, flat-top {ftw[0]:.2f}-{ftw[1]:.2f} s']
    L += [f'NOTE: {n}' for n in r['notes']]
    cov = d.get('fece_cov')
    L.append('FECE (fast ECE) : ' + ('not read' if cov is None else
                                     ', '.join(f'{x0:.2f}-{x1:.2f} s' for x0, x1 in cov) or 'none'))
    m = r['mhd']
    ft = (r['tg'] >= ftw[0]) & (r['tg'] <= ftw[1])
    if m is not None:
        mo = r['mode_on'][ft]
        L.append(f"MHD (coherent mode : {d['mc_name']} spectral peak >= {m['mode_thr']:g} x background in "
                 f"{m['mode_band'][0] / 1e3:g}-{m['mode_band'][1] / 1e3:g} kHz): active {100 * np.mean(mo):.0f} %"
                 + (f" (median {np.nanmedian(r['mode_f'][ft][mo]) / 1e3:.1f} kHz)" if mo.any() else '')
                 + f", quiet {100 * np.mean(r['quiet'][ft]):.0f} %, not measured {100 * np.mean(~r['measured'][ft]):.0f} % "
                   f"of the flat-top")
    L.append(f"\ngradient jumps of HFS R/L_Te_max (mean over {r['params']['jump_win']:g} s after - before, "
             f"heated flat-top only):")
    if not r['jumps']:
        L.append('  none')
    for j in r['jumps']:
        L.append(f"  {j['t']:7.3f} s  {j['dir']:4s} {j['pre']:5.1f} -> {j['post']:5.1f} ({100 * j['rel']:+.0f} %, z {j['z']:+.0f})  "
                 f"r of largest change {j['r_change'] if j['r_change'] is not None else '-'} m  "
                 + f"rise {1e3 * j['rise']:.0f} ms  "
                 + ('BIFURCATION candidate (constant power, fast)' if j['bifurcation'] else
                    'gradual (constant power)' if j['at_constant_power'] else f"power step {j['dP'] / 1e6:+.2f} MW"))
    L.append('\nITB periods: ' + (', '.join(f'{a:.2f}-{b:.2f} s' for a, b in r['itb']) or 'none'))
    L.append(f"\ncandidate windows ({r['kind']}; MHD quiet, heating constant, >= {r['params']['win_min']:g} s):")
    if not r['windows']:
        L.append('  none')
    for a, b in r['windows']:
        ev = [e for e in r['events'] if a <= e['t'] <= b]
        mte = [e for e in ev if e['type'] == 'MTE']
        h = r['heat'][(r['tg'] >= a) & (r['tg'] <= b)].mean() / 1e6
        L.append(f"  {a:7.3f}-{b:7.3f} s ({b - a:.2f} s)  heating {h:.2f} MW  ST {sum(e['type'] == 'ST' for e in ev)}  "
                 f"MTE {len(mte)} (MHD unchanged {sum(bool(e.get('mhd_ok')) for e in mte)})  INV {sum(e['type'] == 'INV' for e in ev)}  "
                 f"GLOBAL {sum(e['type'] == 'GLOBAL' for e in ev)}")
    L.append(f"\nanalysis windows (quasi-stationary heating >= {r['params']['win_min']:g} s, split at {r['params']['win_len']:g} s; "
             "class: cand = ITB and MHD quiet, itb_mhd = ITB with MHD, mhd = MHD active, nomc = no Mirnov data; "
             "MHD = % of the time with a coherent mode (median frequency kHz)):")
    L.append('     t0-t1 [s]     P[MW]  R/LTe  rho*T   ITB%  jump      MHD% (kHz)  ST MTE INV GLB  class')
    for w in r.get('awin', []):
        def f(x, fmt, sc=1.0):
            return fmt.format(x * sc) if x is not None and np.isfinite(x) else '-'
        L.append(f"  {w['t0']:6.2f}-{w['t1']:6.2f}  {f(w['P'], '{:5.2f}'):>5s}  {f(w['RLT'], '{:5.1f}'):>5s}  "
                 f"{f(w['rhoT'], '{:.4f}'):>6s}  {f(w['itb'], '{:4.0f}', 100):>4s}  {w['jump']:8s}  "
                 f"{mode_text(w):>10s}  "
                 f"{w['ST']:3d} {w['MTE']:3d} {w['INV']:3d} {w['GLOBAL']:3d}  {w['cls']}")
    mtes = [e for e in r['events'] if e['type'] == 'MTE']
    L.append(f'\nMTE events ({len(mtes)}; drop 2-3 channels off axis + rise outside, quiet center):')
    for e in mtes:
        win = any(a <= e['t'] <= b for a, b in r['windows'])
        L.append(f"  {e['t']:8.4f} s {e['side']}  drop {e['r_drop'][0]:.3f}-{e['r_drop'][1]:.3f} m ({e['drop']:+.1f} %), rise at "
                 f"{e['r_rise']:.3f} m ({e['rise']:+.1f} %)  q=2 at {e.get('R_q2') or float('nan'):.3f} m  MC ratio "
                 f"{e['mc_ratio'] if e['mc_ratio'] is None else round(e['mc_ratio'], 2)}" + ('  [in window]' if win else ''))
    from collections import Counter
    c = Counter(e['type'] for e in r['events'])
    L.append('\nall events in the plasma: ' + ', '.join(f'{k} {c.get(k, 0)}' for k in EV_STYLE))
    L.append('\nfigures:')
    L += [f'  {f}' for f in figs]
    return '\n'.join(L)


def to_json(d, r, figs):
    def clean(x):
        if isinstance(x, dict):
            return {k: clean(v) for k, v in x.items()}
        if isinstance(x, (list, tuple)):
            return [clean(v) for v in x]
        if isinstance(x, (np.floating, float)):
            return None if not np.isfinite(x) else float(x)
        if isinstance(x, (np.integer, np.bool_)):
            return x.item()
        return x
    return clean(dict(shot=d['shot'], plasma=r['pt'], flat_top=r['ftw'], notes=r['notes'], kind=r['kind'],
                      jumps=r['jumps'], itb=r['itb'], windows=r['windows'], analysis_windows=r.get('awin', []), events=r['events'], figures=figs,
                      params={k: v for k, v in r['params'].items()}))


# ----------------------------------------------------------------- main
def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument('shot', type=int)
    ap.add_argument('--trange', type=float, nargs=2, default=None, help='analysis range [s] (default: whole plasma)')
    ap.add_argument('--mc', default=em.DEFAULTS['mc'], help='Mirnov coil (default MC06; magnetics occurrence 1)')
    ap.add_argument('--occ', type=int, choices=(0, 1), default=1,
                    help='equilibrium occurrence: 1 NICE with polarimetry (default), 0 magnetics only')
    ap.add_argument('--band', type=float, nargs=2, default=[x / 1e3 for x in em.DEFAULTS['band']],
                    help='Mirnov band [kHz] (default 0 20; the coherent peak is searched from 0.3 kHz)')
    ap.add_argument('--mode-peak', type=float, default=em.DEFAULTS['mode_peak'],
                    help='MHD active if the spectral peak >= this x the background (default 10; noise: up to about 6)')
    ap.add_argument('--jump-z', type=float, default=em.DEFAULTS['jump_z'], help='gradient jump: step / noise (default 4)')
    ap.add_argument('--jump-rel', type=float, default=em.DEFAULTS['jump_rel'], help='gradient jump: relative step (default 0.25)')
    ap.add_argument('--win-min', type=float, default=em.DEFAULTS['win_min'], help='shortest candidate window [s] (default 0.3)')
    ap.add_argument('--ece-scale', type=float, default=0.4, help='ECE traces: 1 %% of Te = this many cm (default 0.4)')
    ap.add_argument('--seg', type=float, default=1.0, help='length of the window figures [s] (default 1)')
    ap.add_argument('--max-figs', type=int, default=6, help='at most this many window figures (default 6)')
    ap.add_argument('--fece', choices=('auto', 'off'), default='auto', help='FECE in the window figures if it covers them')
    ap.add_argument('--out', default=None, help='output folder (default figs/quicklook/{shot})')
    ap.add_argument('--cache', action='store_true', help='keep / reuse the data read (data/quicklook_cache)')
    a = ap.parse_args()
    matplotlib.use('Agg')
    p = dict(em.DEFAULTS, mc=a.mc, band=(a.band[0] * 1e3, a.band[1] * 1e3), mode_peak=a.mode_peak, jump_z=a.jump_z, jump_rel=a.jump_rel, win_min=a.win_min)
    d = load(a.shot, a.cache, a.mc, a.occ)
    t0 = time.time()
    r = em.analyse(d, p, a.trange)
    print(f'analysed in {time.time() - t0:.1f} s')
    out = a.out or os.path.join(BASE, 'figs', 'quicklook', str(a.shot))
    os.makedirs(out, exist_ok=True)
    figs = [os.path.join(out, f'timeline_{a.shot}.png')]
    fig_timeline(d, r, figs[0])
    if r['E'] is not None:
        for tr in segments(r['windows'], r['events'], a.seg, a.max_figs):
            fn = os.path.join(out, f'window_{a.shot}_{tr[0]:.2f}-{tr[1]:.2f}.png')
            name = fig_window(d, r, tr, fn, a.fece, scale=a.ece_scale)['name']
            figs.append(fn)
            print(f'  {os.path.basename(fn)} ({name})')
    txt = summary(d, r, figs)
    with open(os.path.join(out, f'quicklook_{a.shot}.txt'), 'w') as fh:
        fh.write(txt + '\n')
    with open(os.path.join(out, f'quicklook_{a.shot}.json'), 'w') as fh:
        json.dump(to_json(d, r, figs), fh, indent=1)
    print(txt)
    print(f'total {time.time() - t0:.1f} s after reading')


if __name__ == '__main__':
    main()
