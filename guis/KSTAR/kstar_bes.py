#!/usr/bin/env python
"""KSTAR data for the BES viewer (kstar_bes_gui.py) : BES, ECE, Mirnov coils and the main plasma parameters.

BES follows fluctana/dev/kstarbes.py : nodes \\BES_vvrr:FOO [V], :RPOS and :VPOS [mm] of the KSTAR tree, vv = 01-04 (vertical,
01 is the lowest row) and rr = 01-16 (radial, R increasing), and its hdf5 files BES.<shot>.h5 (read only, nothing is written).
The server always sends a BES channel as a whole (setTimeContext has no effect on it), so all channels of a shot are read
once and stay in memory : about 0.65 GB for a 10 s shot (16 bit samples of the digitizer, 1/32768 V).
The other signals are read with kstar_io.py (server $MDSPLUS_SERVER, several connections in parallel).

Units returned : time [s], R and z [m], BES [V], Te [keV], Ip [MA], powers [MW], ne [1e19 m-3], W [kJ], coil currents [kA].
"""
import os

import h5py
import numpy as np
from scipy import signal

import kstar_io as kio
from kstar_efit import time_scale
from kstardata import mc_pos # fluctana, path set by kstar_io
from datapath import data_path

BES_PATHS = ('/home/users/mjchoi/data/KSTAR/bes_data/', '/Users/mjchoi/Work/data/KSTAR/bes_data/') # nKSTAR, local (kstarbes.py)
if os.environ.get('FLUCTANA_DATA'): BES_PATHS = (data_path('KSTAR/bes_data', None),)
LSB = 1/32768     # [V] step of the BES digitizer
OFFSET_TIME = 0.01 # [s] BES offset : median of the first samples, before the plasma light
ECE_RES = 1e-4    # [s] ECE of the viewer : averages over this time
MIRNOV = ('MC1T07', 'MC1T08') # default coils : toroidal array, 110.4 and 132.5 deg (kstardata/mc_pos.py); MC1T06 is dead in 2025
MIRNOV_ANGLE = {c: float(np.degrees(a)) for arr in mc_pos.get_mc_pos() for c, a in arr.items()} # MC1T01-20 toroidal, MC1P01-22 poloidal [deg]
MIRNOV_FS = 5e5   # [Hz] Mirnov data (2 MHz) are reduced to this rate, with an anti-aliasing filter


def expand_clist(clist):
    """['BES_0101-0416'] -> ['BES_0101', 'BES_0102', ...] (as kstarbes.py)"""
    out = []
    for c in clist:
        if len(c) == 13 and c.startswith('BES_') and c[8] == '-':
            for v in range(int(c[4:6]), int(c[9:11]) + 1):
                out += [f'BES_{v:02d}{r:02d}' for r in range(int(c[6:8]), int(c[11:13]) + 1)]
        elif len(c) == 8 and c.startswith('BES_') and c[4:].isdigit():
            out.append(c)
        else:
            raise ValueError(f'BES channel "{c}": use BES_0208 or BES_0101-0416')
    return out


def block_average(t, y, res):
    n = int(round(res/np.median(np.diff(t)))) if res > 0 and len(t) > 1 else 1
    if n <= 1 or len(t) < n: return t, y
    m = len(t)//n
    return t[:m*n].reshape(m, n).mean(axis=1), y[:m*n].reshape(m, n).mean(axis=1)


# ---------------------------------------------------------------- BES
class BesShot:
    """All samples of the BES channels of a shot : from the hdf5 file of kstarbes.py if there is one, else from MDSplus."""

    def __init__(self, shot, clist):
        self.shot, self.clist = int(shot), list(clist)
        files = [f'{p}{self.shot:06d}/BES.{self.shot:06d}.h5' for p in BES_PATHS]
        self.fname = next((f for f in files if os.path.exists(f)), None)
        t0, t1, self.n = self._read_hdf5() if self.fname else self._read_mds()
        self.t0, self.fs = float(t0), round(1/(t1 - t0)/1000)*1000.0
        m = max(1, int(OFFSET_TIME*self.fs))
        self.offset = np.array([np.median(self.raw(k, 0, m)) for k in range(len(self.clist))])

    @staticmethod
    def _pack(v):
        """Samples as the 16 bit numbers of the digitizer, if they are ; v : [V], or [uV] if integer (hdf5 files)."""
        scale = 1e-6 if v.dtype.kind in 'iu' else 1.0
        head = v[:20000]*(scale/LSB)
        lim = 32767*LSB/scale
        if np.abs(head - np.round(head)).max() < 0.05 and v.min() >= -lim and v.max() <= lim:
            return np.round(v*(scale/LSB)).astype(np.int16)
        return (v*scale).astype(np.float32)

    def _read_hdf5(self):
        self.source, self.y, R, z = 'hdf5', [], [], []
        with h5py.File(self.fname, 'r') as f:
            time = f['TIME']
            for c in self.clist:
                if c not in f: raise ValueError(f'no {c} in {self.fname}')
                self.y.append(self._pack(f[c][:]))
                if 'RPOS' in f[c].attrs: # [m]
                    R.append(float(np.ravel(f[c].attrs['RPOS'])[0])); z.append(float(np.ravel(f[c].attrs['ZPOS'])[0]))
                elif c + '_RPOS' in f: # files of 2023 [mm]
                    R.append(float(f[c + '_RPOS'][()])/1000); z.append(float(f[c + '_ZPOS'][()])/1000)
                else:
                    R.append(np.nan); z.append(np.nan)
            out = float(time[0]), float(time[1]), len(time)
        self.R, self.z = np.array(R), np.array(z)
        return out

    def _read_mds(self):
        self.source = 'MDSplus'
        def channel(m, c):
            pos = [kio._float(m.value(f'\\{c}:{q}'))/1000 for q in ('RPOS', 'VPOS')] # [mm] -> [m]
            return self._pack(np.asarray(m.get(f'\\{c}:FOO'))), pos
        def base(m):
            t = f'_t = dim_of(\\{self.clist[0]}:FOO); '
            return np.asarray(m.get(t + '[_t[0], _t[1]]'), float)
        res = kio.parallel(self.shot, [base] + [lambda m, c=c: channel(m, c) for c in self.clist])
        bad = [(c, r) for c, r in zip(['time base'] + self.clist, res) if r is None or isinstance(r, Exception)]
        if bad: raise ValueError(f'BES of {self.shot} not read from MDSplus : {bad[0][0]} : {bad[0][1]}')
        self.y = [r[0] for r in res[1:]]
        self.R, self.z = np.array([r[1] for r in res[1:]]).T
        n = min(len(y) for y in self.y)
        return res[0][0], res[0][1], n

    def raw(self, k, i1, i2):
        """Samples i1:i2 of the channel index k [V]."""
        v = self.y[k][i1:i2]
        return v*LSB if v.dtype == np.int16 else v.astype(float)

    def volts(self, k, i1, i2):
        """The same without the offset."""
        return self.raw(k, i1, i2) - self.offset[k]

    def samples(self, trange):
        """First and last + 1 sample of a time range."""
        i1, i2 = (int(np.clip(round((t - self.t0)*self.fs), 0, self.n)) for t in trange)
        return i1, i2

    def time(self, i1, i2):
        return self.t0 + np.arange(i1, i2)/self.fs

    def level(self, k, res=1e-3):
        """time, signal [V] averaged over res [s], of the whole shot."""
        m = int(round(res*self.fs))
        n = self.n//m
        y = self.y[k][:n*m].reshape(n, m).mean(axis=1, dtype=float)
        return self.t0 + ((np.arange(n) + 0.5)*m - 0.5)/self.fs, y*(LSB if self.y[k].dtype == np.int16 else 1) - self.offset[k]


def low_pass(t, y, fc):
    """Zero phase low pass at fc [Hz] of the levels y [channel, time]."""
    fs = 1/np.median(np.diff(t))
    return signal.sosfiltfilt(signal.butter(2, fc, fs=fs, output='sos'), y, axis=-1)


# ---------------------------------------------------------------- ECE
def in_range(m, expr, trange, dt=None):
    """Data of an expression in a time range, dt [s] : reduced by the server (None : all samples)."""
    try:
        return np.asarray(m.get(f'setTimeContext({trange[0]:.7f},{trange[1]:.7f},{f"{dt:g}" if dt else "*"}),{expr}'), float).ravel()
    finally:
        m.reset_context()


def ece_data(shot, trange, Rrange):
    """time [s], R [cm], Te [keV] [channel, time], names of the ECE channels in Rrange [m], sorted by R.
    Offset : average over -0.5 to -0.1 s. Channels without a signal are left out."""
    names, R = kio.parallel(shot, [kio.ece_positions])[0]
    sel = [k for k in np.argsort(R) if np.isfinite(R[k]) and Rrange[0] <= R[k] <= Rrange[1]]
    if not sel: raise ValueError(f'no ECE channel in R {Rrange[0]:g}-{Rrange[1]:g} m')
    dt = (trange[1] - trange[0])/50000 if trange[1] - trange[0] > 1 else None # long : reduced by the server
    def read(m, c):
        t, y = in_range(m, f'dim_of(\\{c})', trange, dt), in_range(m, f'\\{c}', trange, dt)
        if len(t) != len(y) or len(t) < 3: return None
        return *block_average(t, y, ECE_RES), np.mean(in_range(m, f'\\{c}', (-0.5, -0.1), 1e-3))
    res = kio.parallel(shot, [lambda m, c=names[k]: read(m, c) for k in sel])
    ch = [(k, r) for k, r in zip(sel, res) if isinstance(r, tuple) and np.isfinite(r[1]).all() and np.std(r[1]) > 0]
    if not ch: raise ValueError(f'no ECE data in {trange[0]:g}-{trange[1]:g} s')
    t = max((r[0] for _, r in ch), key=len)
    if len(t) < 3: raise ValueError(f'less than 3 ECE samples in {trange[0]:g}-{trange[1]:g} s')
    Te = np.array([(r[1] if len(r[0]) == len(t) else np.interp(t, r[0], r[1])) - r[2] for _, r in ch])*1e-3
    return t, np.array([R[k] for k, _ in ch])*100, Te, [names[k] for k, _ in ch]


# ---------------------------------------------------------------- Mirnov coils
def mirnov_level(shot, trange):
    """Signal of every Mirnov coil in a short time range : {name: rms [mV] of 2-200 kHz, without spikes (median), None : no data}"""
    def level(m, c):
        y = in_range(m, f'\\{c}:FOO', trange)
        t = in_range(m, f'_t = dim_of(\\{c}:FOO), [_t[0], _t[1]]', trange)
        y = signal.sosfiltfilt(signal.butter(4, [2e3, 2e5], 'bandpass', fs=1/(t[1] - t[0]), output='sos'), y)
        return 1.4826e3*float(np.median(np.abs(y)))
    res = kio.parallel(shot, [lambda m, c=c: level(m, c) for c in MIRNOV_ANGLE])
    return {c: r if isinstance(r, float) else None for c, r in zip(MIRNOV_ANGLE, res)}


def mirnov_data(shot, trange, pad, coils=MIRNOV, have=None):
    """time, data [V] of the two Mirnov coils in trange, with pad [s] on both sides, names of the coils ; second data None :
    not available. have : result for a longer time range, used if it contains trange and is of the same coils."""
    a, b = trange[0] - pad, trange[1] + pad
    if have is not None and have[3] == tuple(coils) and have[0][0] <= trange[0] and trange[1] <= have[0][-1]:
        ok = slice(*np.searchsorted(have[0], (a, b)))
        out = tuple(None if v is None else v[ok] for v in have[:3])
    else:
        def coil(m, c):
            y = in_range(m, f'\\{c}:FOO', (a, b))
            t = in_range(m, f'_t = dim_of(\\{c}:FOO), [_t[0], _t[1]]', (a, b))
            q = max(1, int(round(1/(t[1] - t[0])/MIRNOV_FS)))
            if np.std(y) < 1e-4: raise ValueError(f'no signal of {c}')
            y = signal.resample_poly(y - np.mean(y), 1, q).astype(np.float32)
            return t[0] + np.arange(len(y))*q*(t[1] - t[0]), y
        c1, c2 = kio.parallel(shot, [lambda m, c=c: coil(m, c) for c in coils])
        if not isinstance(c1, tuple): raise ValueError(f'no {coils[0]} data : {c1}')
        out = c1[0], c1[1], c2[1] if isinstance(c2, tuple) and len(c2[1]) == len(c1[1]) else None
    if len(out[0]) < 100: raise ValueError(f'no {coils[0]} data in {trange[0]:g}-{trange[1]:g} s')
    return *out, tuple(coils)


# ---------------------------------------------------------------- signals of the Timeline tab
# key : candidates (node, scale), sampling [s] ; the others are in kstar_io.TRACES
TL_NODES = {
    'ip': ([('PCRC03', -1e-6)], 1e-3), 'ip_ref': ([('SYTIPREFA', -1e-6)], 0.01),
    'ne': ([('NE_TCI01', 1.0), ('NE_INTER01', 1/1.9)], 1e-3), # second one : before the TCI, as kstarmds.py
    'prad': ([('IRVB1_PRAD', 1.0)], 0.01), 'wdia': ([('WTOT_DLM03', 1.0)], 0.01),
    'da': ([('POL_HA59:FOO', -1.0), ('POL_HA02', -1.0)], 0.5e-3),
    'rmp_t': ([('PCRMPTJULI', 1e-3)], 0.01), 'rmp_m': ([('PCRMPMJULI', 1e-3)], 0.01), 'rmp_b': ([('PCRMPBJULI', 1e-3)], 0.01),
}
TL_EFIT = {'q95': 1.0, 'wmhd': 1e-3, 'betan': 1.0, 'betap': 1.0, 'li': 1.0}
TL_TE_R = [1.8, 2.0, 2.15] # [m] ECE Te at the nearest channels


def timeline_data(shot, efit='EFIT01', pad=0.1, coils=MIRNOV):
    """Signals of the Timeline tab : dict of (time, data) ; 'range' : plasma [s], 'missing' : keys without data,
    'mirnov' : see mirnov_data, 'te' : list of (label, time, Te [keV])."""
    def node(m, cands, dt):
        for n, scale in cands:
            s = m.signal(n, dt=dt, scale=scale)
            if s is not None and np.isfinite(s[1]).any(): return s
    def scalar(m, k, scale):
        v = np.asarray(m.get('\\' + k, efit), float).ravel()
        t = np.asarray(m.get(f'dim_of(\\{k})', efit), float).ravel()*time_scale(efit)
        return (t, v*scale) if len(v) == len(t) and len(v) > 1 else None
    tasks = {k: lambda m, a=a: node(m, *a) for k, a in TL_NODES.items()}
    tasks |= {k: lambda m, k=k, s=s: scalar(m, k, s) for k, s in TL_EFIT.items()}
    heat = {'nb1': [f'pnb_1{s}' for s in 'abc'], 'nb2': [f'pnb_2{s}' for s in 'abc'], 'ec': [f'pec{n}' for n in kio.EC_SYS]}
    for k in sum(heat.values(), []):
        tasks[k] = lambda m, a=kio.TRACES[k]: m.signal(a[0], a[1], a[3], a[2])
    tasks['pos'] = kio.ece_positions
    out = {'te': [], 'range': (0.0, 10.0)}
    try:
        res = dict(zip(tasks, kio.parallel(shot, list(tasks.values()))))
    except ConnectionError as e: # BES can still come from its hdf5 file
        return {**out, 'missing': [*TL_NODES, *TL_EFIT, *heat, 'mirnov', 'te'], 'error': str(e)}
    res = {k: v for k, v in res.items() if isinstance(v, tuple)}
    out.update({k: res[k] for k in (*TL_NODES, *TL_EFIT) if k in res})
    for k, keys in heat.items(): # sum of the sources ; 0 outside the times of a source
        s = [res[j] for j in keys if j in res]
        if s:
            t = np.arange(min(x[0][0] for x in s), max(x[0][-1] for x in s), 5e-3)
            out[k] = t, sum(np.interp(t, x[0], np.nan_to_num(x[1]), left=0, right=0) for x in s)

    if 'ip' in out: # sign : Ip can be negative
        t, y = out['ip']
        ok = np.isfinite(y)*(t > -0.5)
        sign = np.sign(np.sum(y[ok])) or 1
        for k in ('ip', 'ip_ref'):
            if k in out: out[k] = (out[k][0], out[k][1]*sign)
        on = np.flatnonzero(ok*(y*sign > 0.05))
        if len(on) > 1: out['range'] = (float(t[on[0]]), float(t[on[-1]]))
    try: # the spectrogram is computed by draw_tl_mirnov of the GUI
        out['mirnov'] = mirnov_data(shot, out['range'], pad, coils)
    except Exception as e:
        out['mirnov_error'] = str(e)
    if 'pos' in res: # ECE nearest to TL_TE_R
        names, R = res['pos']
        near = [[k for k in np.argsort(np.abs(R - r))[:4] if abs(R[k] - r) < 0.05] for r in TL_TE_R] # some channels can be dead
        ch = sorted(set(sum(near, [])))
        sig = dict(zip(ch, kio.parallel(shot, [lambda m, c=names[k]: m.ctx_signal(c, dt=2e-3) for k in ch]))) if ch else {}
        for ks in near:
            k = next((k for k in ks if isinstance(sig[k], tuple) and np.std(sig[k][1]) > 0), None)
            if k is None: continue
            t, y = sig[k]
            pre = (t > -0.5)*(t < -0.1)
            out['te'].append((f'{names[k]} (R = {R[k]:.2f} m)', t, (y - (np.mean(y[pre]) if pre.any() else 0))*1e-3))
    out['missing'] = [k for k in (*TL_NODES, *TL_EFIT, *heat, 'mirnov', 'te') if not out.get(k)]
    return out
