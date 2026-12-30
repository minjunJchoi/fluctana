#!/usr/bin/env python
"""KSTAR BES data for the viewer kstar_bes_gui.py (the other signals : kstar_io.py).

BES follows fluctana/dev/kstarbes.py : nodes \\BES_vvrr:FOO [V], :RPOS and :VPOS [mm] of the KSTAR tree, vv = 01-04 (vertical,
01 is the lowest row) and rr = 01-16 (radial, R increasing), and its hdf5 files BES.<shot>.h5 (read only, nothing is written).
The server always sends a BES channel as a whole (setTimeContext has no effect on it), so all channels of a shot are read
once and stay in memory : about 0.65 GB for a 10 s shot (16 bit samples of the digitizer, 1/32768 V).

Units returned : time [s], R and z [m], BES [V].
"""
import os

import h5py
import numpy as np

import kstar_io as kio
from datapath import data_path # fluctana, path set by kstar_io

BES_PATHS = ('/home/users/mjchoi/data/KSTAR/bes_data/', '/Users/mjchoi/Work/data/KSTAR/bes_data/') # nKSTAR, local (kstarbes.py)
if os.environ.get('FLUCTANA_DATA'): BES_PATHS = (data_path('KSTAR/bes_data', None),)
LSB = 1/32768     # [V] step of the BES digitizer
OFFSET_TIME = 0.01 # [s] BES offset : median of the first samples, before the plasma light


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
