#!/usr/bin/env python
"""Overview of one WEST shot for choosing the reference time (GUI 'Shot' tab).

A compact version of check_west_plasma_control.py. Data through west_io.py
(fluctana westdata : hdf5 file if it exists, otherwise IMAS on altair):
  left  : time traces  Ip and Bt | P_LH1, P_LH2, P_Ohm, P_rad_core | ne and W_MHD |
          q0, q_min and the shear at q=2 | ECE Te at the core and on the HFS
  right : at the selected time  q (NICE EQ_1) and SECE Te versus mid-plane R |
          equilibrium (flux surfaces, wall, ECE channel positions, EC cold resonance)

With several shots each shot has its own colour and values() gives the main parameters
of every shot at the selected time (GUI comparison table).

usage (stand alone)
  python west_shot_overview.py 63702 --time 8
  python west_shot_overview.py 63702 65427 65415 --time 6
"""
import os
import sys

import numpy as np

import west_io as wio
EC_FREQ = 104.9          # [GHz] for the EC cold resonance line


def _sig(shot, cname, scale=1.0, tree=None):
    sig = wio.signal(shot, cname, tree=tree)
    return None if sig is None else (sig[0], sig[1] * scale)


def read_shot(shot):
    """Traces, equilibrium and ECE of a shot (dict), through west_io.py (fluctana westdata :
    hdf5 file, or IMAS on altair); raises FileNotFoundError if there is no data at all."""
    d = dict(shot=shot)
    d['ip'] = _sig(shot, 'Ip', 1e-6)
    if d['ip'] is None:
        raise FileNotFoundError(f'no Ip for shot {shot} (hdf5 file or IMAS)')
    d['ip'] = (d['ip'][0], np.abs(d['ip'][1]))          # either sign of Ip
    d['bt'] = _sig(shot, 'Bt')
    if d['bt'] is not None:
        d['bt'] = (d['bt'][0], np.abs(d['bt'][1]))
    lh = wio.channels(shot, ['P_LH1-2'])
    lhd = dict(zip(lh['clist'], lh['data'])) if lh else {}
    d['plh1'], d['plh2'] = [(lh['time'], lhd[c] * 1e-6) if c in lhd else None for c in ('P_LH1', 'P_LH2')]
    d['pohm'], d['prad'] = _sig(shot, 'P_Ohm', 1e-6), _sig(shot, 'P_rad_core', 1e-6)
    d['ne'] = _sig(shot, 'ne', 1e-19)
    eq = wio.equilibrium(shot, occ=1)
    d['eq_name'] = None
    if eq is not None:
        d['eq_name'] = f"EQ_{eq['occ']}"
        for k in ('q_axis', 'q_min', 'W_MHD', 'R_axis'):
            sig = wio.signal(shot, k, tree=eq['occ'])
            if sig is not None:
                eq[k] = np.interp(eq['TIME'], sig[0], sig[1], left=np.nan, right=np.nan)
        d['eq'] = eq
    # SECE : time, R, Te [nch, nt] sorted by R ; channels without data are skipped
    ece = wio.channels(shot, ['SECE01-25'])
    d['ece'] = None
    if ece is not None:
        ok = np.array([np.isfinite(v).any() and np.nanmax(v) > 0 for v in ece['data']], bool)
    if ece is not None and ok.any():
        o = np.argsort(ece['rpos'][ok])
        d['ece'] = dict(time=ece['time'], R=ece['rpos'][ok][o], names=[c for c, k in zip(ece['clist'], ok) if k],
                        te=ece['data'][ok][o] * 1e-3)
        d['ece']['names'] = [d['ece']['names'][i] for i in o]
    # flat-top window for the time axis : Ip above 10 % of its maximum (+- 0.5 s)
    if d['ip'] is not None:
        t, ip = d['ip']
        on = np.where(ip > 0.1 * np.nanmax(ip))[0]
        d['trange'] = (max(t[on[0]] - 0.5, t[0]), min(t[on[-1]] + 0.5, t[-1])) if len(on) else (t[0], t[-1])
    else:
        d['trange'] = (0.0, 15.0)
    d['shear'] = _shear_q2(d.get('eq'))
    return d


def _shear_q2(eq):
    """Magnetic shear at the outermost q = 2 crossing versus time (as check_west_plasma_control.py)."""
    if eq is None or 'R_OUT' not in eq:
        return None
    Q = eq['Q']
    rho = (eq['R_OUT'] - eq['R_IN']) / 2
    rho = rho / rho[:, -1:]
    nr = Q.shape[1]
    cross = np.sign(Q[:, :-1] - 2.0) * np.sign(Q[:, 1:] - 2.0) < 0
    it = np.where(cross.any(axis=1))[0]
    s = np.full(len(Q), np.nan)
    if len(it):
        j = (nr - 2) - np.argmax(cross[it, ::-1], axis=1)
        j0, j1 = np.clip(j - 2, 0, nr - 1), np.clip(j + 3, 0, nr - 1)
        wq = (2.0 - Q[it, j]) / (Q[it, j + 1] - Q[it, j])
        rq = rho[it, j] + wq * (rho[it, j + 1] - rho[it, j])
        s[it] = rq / 2.0 * (Q[it, j1] - Q[it, j0]) / (rho[it, j1] - rho[it, j0])
    return eq['TIME'], s


def _near(series, t, win=0.01):
    """Value at time t : mean over +-win [s] (NaN samples skipped), the nearest sample if the
    window is empty ; NaN if t is outside the signal."""
    if series is None:
        return np.nan
    tt, v = series
    if not len(tt) or t < tt[0] - win or t > tt[-1] + win:
        return np.nan
    m = np.abs(tt - t) <= win
    if m.any():
        x = v[m]
        return float(np.nanmean(x)) if np.isfinite(x).any() else np.nan
    return float(v[np.argmin(np.abs(tt - t))])


def _eq_index(eq, t):
    """Index of the equilibrium time nearest to t, or None if t is outside the equilibrium times."""
    T = eq['TIME']
    step = float(np.median(np.diff(T))) if len(T) > 1 else 0.1
    it = int(np.argmin(np.abs(T - t)))
    return it if abs(T[it] - t) <= max(0.1, 3 * step) else None


SHOT_COLORS = ('tab:blue', 'tab:orange', 'tab:green', 'tab:red', 'tab:purple', 'tab:brown', 'tab:pink', 'tab:olive')


def _q2(eq, it):
    """HFS / LFS mid-plane R of the outermost q = 2 crossing at time index it (nan if none)."""
    dq = eq['Q'][it, :] - 2.0
    j = np.where(np.sign(dq[:-1]) * np.sign(dq[1:]) < 0)[0]
    if not len(j):
        return np.nan, np.nan
    j = j[-1]
    w = dq[j] / (dq[j] - dq[j + 1])
    return tuple(float(R[it, j] + w * (R[it, j + 1] - R[it, j])) for R in (eq['R_IN'], eq['R_OUT']))


def values(d, t):
    """Main parameters of one shot at time t (for the comparison table)."""
    bt, ip = _near(d['bt'], t), _near(d['ip'], t)
    out = dict(shot=d['shot'], Bt=bt, Ip=ip, BtIp=bt / ip if ip else np.nan, ne=_near(d['ne'], t),
               P_LH1=_near(d['plh1'], t), P_LH2=_near(d['plh2'], t), q0=np.nan, R_q2=np.nan, shear=np.nan,
               Te0=np.nan, W_MHD=np.nan)
    eq = d.get('eq')
    it = _eq_index(eq, t) if eq is not None else None
    if it is not None:
        out['q0'] = float(eq['q_axis'][it]) if 'q_axis' in eq else float(eq['Q'][it, 0])
        out['R_q2'] = _q2(eq, it)[0]
        if 'W_MHD' in eq:
            out['W_MHD'] = float(eq['W_MHD'][it]) * 1e-3
    if d['shear'] is not None:
        out['shear'] = _near(d['shear'], t)
    ece = d.get('ece')
    if ece is not None and ece['time'][0] <= t <= ece['time'][-1]:
        r_ax = float(np.nanmedian(eq['R_axis'])) if eq is not None and 'R_axis' in eq else 2.5
        i = int(np.argmin(np.abs(ece['R'] - r_ax)))
        out['Te0'] = float(ece['te'][i, int(np.argmin(np.abs(ece['time'] - t)))])
    return out


class Overview:
    """Draws the overview of one or several shots on a matplotlib Figure; set_time(t) updates
    the time marker and the right panels. With several shots each shot has its own colour
    (the line style tells the quantity); ref = shot whose flux surfaces and ECE channels are drawn."""

    FS = 10   # font size

    def __init__(self, fig, ds, t0, ref=None):
        self.fig = fig
        self.ds = [ds] if isinstance(ds, dict) else list(ds)
        self.multi = len(self.ds) > 1
        self.colors = {d['shot']: SHOT_COLORS[i % len(SHOT_COLORS)] for i, d in enumerate(self.ds)}
        self.ref = ref if ref in self.colors else self.ds[0]['shot']
        self.trange = (min(d['trange'][0] for d in self.ds), max(d['trange'][1] for d in self.ds))
        fig.clear()
        gs = fig.add_gridspec(5, 2, width_ratios=[1.25, 1], height_ratios=[1, 1, 1, 1, 1],
                              left=0.06, right=0.96, top=0.95 if self.multi else 0.96, bottom=0.06,
                              wspace=0.28, hspace=0.12)
        self.tax = [fig.add_subplot(gs[i, 0]) for i in range(5)]
        for a in self.tax[1:]:
            a.sharex(self.tax[0])
        gr = gs[:, 1].subgridspec(2, 1, height_ratios=[1, 1.9], hspace=0.22)
        self.pax = fig.add_subplot(gr[0])
        self.eax = fig.add_subplot(gr[1])
        self.tax2 = None
        self._traces()
        self.vl = [a.axvline(t0, color='r', lw=1, alpha=0.6) for a in self.tax]
        self.set_time(t0)

    @property
    def d(self):
        """data of the reference shot"""
        return next(x for x in self.ds if x['shot'] == self.ref)

    def _col(self, d, single):
        return self.colors[d['shot']] if self.multi else single

    def _twin(self, ax, label, color):
        b = ax.twinx()
        b.set_ylabel(label, fontsize=self.FS, color=color)
        b.tick_params(labelsize=self.FS - 1, colors=color)
        ax.set_zorder(b.get_zorder() + 1)          # main axis on top : mouse clicks
        ax.patch.set_visible(False)
        return b

    def _traces(self):
        fs, a, ds, m = self.FS, self.tax, self.ds, self.multi
        tr = self.trange
        win = lambda s: (s[0] > tr[0]) & (s[0] < tr[1])
        # (0) Ip, Bt
        bt_ax = self._twin(a[0], 'Bt [T] (--)', 'tab:blue' if not m else 'k')
        bts = []
        for d in ds:
            if d['ip'] is not None:
                a[0].plot(*d['ip'], color=self._col(d, 'k'))
            if d['bt'] is not None:
                bt_ax.plot(*d['bt'], color=self._col(d, 'tab:blue'), ls='--', lw=1)
                bts.append(d['bt'][1][win(d['bt'])])
        if bts:
            v = np.concatenate(bts)
            if len(v):
                bt_ax.set_ylim(np.nanmin(v) - 0.1, np.nanmax(v) + 0.1)
        a[0].set_ylabel('Ip [MA]', fontsize=fs)
        # (1) powers
        pmax = []
        for d in ds:
            for key, lab, single, ls in (('plh1', 'LH1/FAM', 'tab:blue', '-'), ('plh2', 'LH2/PAM', 'tab:cyan', '-' if not m else '-.'),
                                         ('pohm', 'Ohm', 'k', '--'), ('prad', 'P_rad core', 'tab:red', ':')):
                s = d[key]
                if s is None:
                    continue
                a[1].plot(*s, color=self._col(d, single), ls=ls, lw=1, label=lab if not m else None)
                if win(s).any():
                    pmax.append(np.nanpercentile(s[1][win(s)], 99.5))
        if m:
            for lab, ls in (('LH1/FAM', '-'), ('LH2/PAM', '-.'), ('Ohm', '--'), ('P_rad core', ':')):
                a[1].plot([], [], color='k', ls=ls, lw=1, label=lab)
        a[1].set_ylim(0, max(pmax) * 1.15 + 0.1 if pmax else None)
        a[1].set_ylabel('P [MW]', fontsize=fs)
        a[1].legend(fontsize=fs - 2, loc='upper right', ncol=4, framealpha=0.8)
        # (2) ne, W_MHD
        w_ax = self._twin(a[2], 'W_MHD [kJ]' + (' (--)' if m else ''), 'tab:purple' if not m else 'k')
        for d in ds:
            if d['ne'] is not None:
                a[2].plot(*d['ne'], color=self._col(d, 'tab:green'))
            eq = d.get('eq')
            if eq is not None and 'W_MHD' in eq:
                w_ax.plot(eq['TIME'], eq['W_MHD'] * 1e-3, color=self._col(d, 'tab:purple'), lw=1, ls='--' if m else '-')
        a[2].set_ylabel('ne [1e19]', fontsize=fs, color='tab:green' if not m else 'k')
        # (3) q0 (q_min), shear at q=2
        s_ax = self._twin(a[3], 'shear at q=2' + (' (--)' if m else ''), 'tab:red' if not m else 'k')
        for d in ds:
            eq = d.get('eq')
            if eq is None:
                continue
            if 'q_axis' in eq:
                a[3].plot(eq['TIME'], eq['q_axis'], color=self._col(d, 'k'), lw=1, label='q0' if not m else None)
            if 'q_min' in eq and not m:
                a[3].plot(eq['TIME'], eq['q_min'], color='tab:orange', lw=1, ls='--', label='q_min')
            if d['shear'] is not None:
                s_ax.plot(*d['shear'], color=self._col(d, 'tab:red'), lw=1, ls='--' if m else '-')
        s_ax.set_ylim(-0.5, 2.5)
        a[3].axhline(1, color='gray', lw=0.5, ls=':')
        a[3].set_ylim(0, 4)
        a[3].set_ylabel('q0' + ('' if m else f" ({self.d['eq_name']})"), fontsize=fs)
        if not m:
            a[3].legend(fontsize=fs - 2, loc='upper left', ncol=2, framealpha=0.8)
        # (4) ECE Te : core and HFS channels
        self.te_max = 0.0
        for d in ds:
            ece, eq = d.get('ece'), d.get('eq')
            if ece is None:
                continue
            r_ax = float(np.nanmedian(eq['R_axis'])) if eq is not None and 'R_axis' in eq else 2.5
            for target, single, ls, lab in ((r_ax, 'k', '-', 'core'), (r_ax - 0.15, 'tab:blue', '--', 'HFS')):
                i = int(np.argmin(np.abs(ece['R'] - target)))
                a[4].plot(ece['time'], ece['te'][i], color=self._col(d, single), lw=0.8, ls=ls if m else '-',
                          label=None if m else f"{ece['names'][i]} ({lab}, R {ece['R'][i]:.2f} m)")
            mm = (ece['time'] > tr[0]) & (ece['time'] < tr[1])
            if mm.any():
                self.te_max = max(self.te_max, float(np.nanpercentile(np.nanmax(ece['te'][:, mm], axis=0), 99.5)) * 1.15)
        if m:
            a[4].plot([], [], color='k', lw=0.8, label='core')
            a[4].plot([], [], color='k', lw=0.8, ls='--', label='HFS (axis - 15 cm)')
        a[4].set_ylim(0, None)
        a[4].legend(fontsize=fs - 2, loc='upper right', ncol=2, framealpha=0.8)
        self.te_max = self.te_max or 3.0
        a[4].set_ylabel('Te [keV]', fontsize=fs)
        a[4].set_xlabel('time [s]  (click or <- / -> : select the time)', fontsize=fs)
        a[0].set_xlim(*tr)
        for x in a:
            x.tick_params(labelsize=fs - 1)
            x.grid(alpha=0.3)
        for x in a[:-1]:
            x.tick_params(labelbottom=False)
        if m:   # shot colours, as a legend above the first panel
            hs = [a[0].plot([], [], color=self.colors[d['shot']], lw=3)[0] for d in ds]
            a[0].legend(hs, [str(d['shot']) for d in ds], fontsize=fs - 1, loc='lower left', bbox_to_anchor=(0, 1.0),
                        ncol=len(ds), frameon=False, borderaxespad=0.1, handlelength=1.5)
        else:
            a[0].set_title(f"#{self.ds[0]['shot']}", fontsize=fs + 1)

    def set_time(self, t):
        self.t = float(np.clip(t, *self.trange))
        for v in self.vl:
            v.set_xdata([self.t, self.t])
        self._profiles()
        self._equilibrium()

    def set_ref(self, shot):
        """Reference shot : flux surfaces and ECE channels on the equilibrium plot."""
        if shot in self.colors and shot != self.ref:
            self.ref = shot
            self._equilibrium()

    def values(self):
        return [values(d, self.t) for d in self.ds]

    def _profiles(self):
        fs, ax = self.FS, self.pax
        ax.clear()
        if self.tax2 is not None:
            self.tax2.remove()
        self.tax2 = ax.twinx()
        for d in self.ds:
            eq = d.get('eq')
            it = _eq_index(eq, self.t) if eq is not None and 'R_OUT' in eq else None   # None : shot over
            if it is not None:
                R = np.concatenate([eq['R_IN'][it, ::-1], eq['R_OUT'][it, :]])
                q = np.concatenate([eq['Q'][it, ::-1], eq['Q'][it, :]])
                ax.plot(R, q, color=self._col(d, 'tab:purple'), lw=1.5)
                for Rq in _q2(eq, it):
                    if np.isfinite(Rq):
                        ax.plot(Rq, 2.0, 'o', color=self._col(d, 'tab:purple'), ms=5, mec='k', mew=0.5)
            ece = d.get('ece')
            if ece is not None and ece['time'][0] <= self.t <= ece['time'][-1]:
                i = int(np.argmin(np.abs(ece['time'] - self.t)))
                te = ece['te'][:, i]
                ok = te > 0.1
                self.tax2.plot(ece['R'][ok], te[ok], 'o:', color=self._col(d, 'tab:red'), ms=4, mfc='none', lw=0.8)
        ax.axhline(2, color='gray', lw=0.5, ls=':')
        ax.set_ylim(0, 8)
        ax.set_xlim(2.05, 3.05)
        ax.set_ylabel('q (-)', fontsize=fs, color='tab:purple' if not self.multi else 'k')
        ax.set_xlabel('R [m] (mid-plane)', fontsize=fs)
        self.tax2.set_ylim(0, self.te_max)
        self.tax2.set_ylabel('Te [keV] (o)', fontsize=fs, color='tab:red' if not self.multi else 'k')
        for x in (ax, self.tax2):
            x.tick_params(labelsize=fs - 1)
        if self.multi:
            ax.set_title(f't = {self.t:.3f} s   q (lines), ECE Te (circles)', fontsize=fs)
        else:
            d = self.ds[0]
            ax.set_title(f"t = {self.t:.3f} s   Bt {_near(d['bt'], self.t):.2f} T, Ip {_near(d['ip'], self.t):.3f} MA, "
                         f"ne {_near(d['ne'], self.t):.2f}e19", fontsize=fs)

    def _equilibrium(self):
        fs, ax = self.FS, self.eax
        ax.clear()
        wall = False
        for d in self.ds:
            eq = d.get('eq')
            it = _eq_index(eq, self.t) if eq is not None and 'PSI' in eq else None
            if it is None:                       # no equilibrium at this time (e.g. the shot is over)
                continue
            psi, bnd = eq['PSI'][it], eq['PSI_BND'][it]
            mid = (np.abs(eq['Z']) < 0.3) & np.isfinite(psi)
            pa = psi[mid][np.argmax(np.abs(psi[mid] - bnd))]
            psin = (psi - pa) / (bnd - pa)
            ref = d['shot'] == self.ref
            if ref:
                ax.contour(eq['R'], eq['Z'], psin, levels=np.arange(0.1, 1.0, 0.1), colors='0.6', linewidths=0.5)
            ax.contour(eq['R'], eq['Z'], psin, levels=[1.0], colors=[self._col(d, 'k')], linewidths=2.0 if ref else 1.2)
            if not wall and 'WALL_R' in eq:
                ax.plot(eq['WALL_R'], eq['WALL_Z'], color='0.3', lw=1)
                wall = True
            if ref:
                ece = d.get('ece')
                if ece is not None:
                    ax.plot(ece['R'], np.zeros_like(ece['R']), '|', color='tab:blue', ms=8, mew=1.2, label=f"SECE channels (#{d['shot']})")
            bt = _near(d['bt'], self.t)
            if np.isfinite(bt):
                ax.axvline(27.992 * bt * 2.5 / EC_FREQ, color=self._col(d, 'tab:red'), ls='--', lw=1,
                           label=f'EC cold resonance ({EC_FREQ:g} GHz)' if (ref or not self.multi) else None)
        if not wall:
            ax.text(0.5, 0.5, 'no equilibrium', ha='center', transform=ax.transAxes)
            return
        ax.set_aspect('equal', adjustable='box')
        ax.set_xlabel('R [m]', fontsize=fs)
        ax.set_ylabel('Z [m]', fontsize=fs)
        ax.tick_params(labelsize=fs - 1)
        ax.legend(fontsize=fs - 2, loc='upper right', framealpha=0.8)
        d = self.d
        ax.set_title(f"{d['eq_name']} at {self.t:.3f} s" + (f"   (flux surfaces: #{self.ref})" if self.multi else ''), fontsize=fs)


if __name__ == '__main__':
    import matplotlib.pyplot as plt
    # python west_shot_overview.py SHOT [SHOT ...] [--time T]
    args = sys.argv[1:]
    t0 = float(args[args.index('--time') + 1]) if '--time' in args else 8.0
    shots = [int(x) for x in args[:args.index('--time')] if True] if '--time' in args else [int(x) for x in args]
    fig = plt.figure(figsize=(12, 9.5))
    ov = Overview(fig, [read_shot(s) for s in shots], t0)
    plt.show()
