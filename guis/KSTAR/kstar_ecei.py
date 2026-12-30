#!/usr/bin/env python
"""KSTAR ECEI data for the viewer kstar_ecei_gui.py (read only, nothing is written).

Three devices with a fixed array of 24 (vertical) x 8 (radial) channels : GT, GR, HT (L, H, G before shot 19392).
Channel ECEI_<dev>vvff : vv = 01-24 vertical, ff = 01-08 radial (frequency; 01 : lowest frequency, largest R).
Sources, in this order :
  shot > 35000 : hdf5 file ECEI.<shot>.<dev>.h5 of kstareceirt.py (TIME, channels in [uV], positions in the attributes),
                 else the tree ECEI of the MDSplus server ($MDSPLUS_SERVER)
  before       : hdf5 files of kstarecei.py (/ECEI/<channel>/Voltage in [0.1 mV]); time base and positions by KstarEcei
The data are large (1 MHz, 192 channels, 12 s : 4.6 GB per device as 16 bit numbers), so only the requested time range is read.

Units returned : time [s], R and z [m], signal [V] without the offset.
"""
import os
import re

import h5py
import numpy as np

import kstar_io as kio # also the path of fluctana

NROW, NCOL = 24, 8
RT_SHOT = 35000 # later shots : format of kstareceirt.py
OFFSET = (-0.08, -0.02) # [s] offset : median of this time (kstareceirt.py)

# LO frequency [GHz], lens focus and zoom [mm] of 37384 - 37400 (TF 30 kA, O-mode), for shots without these values in the tree
NOMINAL = {'GT': (77.0, 360.0, 150.0), 'GR': (84.0, 290.0, 150.0), 'HT': (91.0, 265.0, 660.0)}


def devices(shot):
    """Names of the three devices of a shot."""
    return ('GT', 'GR', 'HT') if shot >= 19392 else ('L', 'H', 'G')


def channels(dev):
    return [f'ECEI_{dev}{v:02d}{f:02d}' for v in range(1, NROW + 1) for f in range(1, NCOL + 1)]


class EceiShot:
    """One device of a shot. clist : channels; R, z [m]; fs [Hz]; offset, offstd [V] : median and standard deviation of
    the offset time; missing : channels without data (read as 0);
    approx_pos : nominal positions."""

    def __init__(self, shot, dev):
        self.shot, self.dev, self.clist = int(shot), dev, channels(dev)
        self.missing, self.approx_pos = set(), False
        if self.shot > RT_SHOT:
            import kstareceirt
            self.fname = f'{kstareceirt.ECEI_PATH}{self.shot:06d}/ECEI.{self.shot:06d}.{dev}.h5'
            if os.path.exists(self.fname): self._open_rt()
            else: self._open_mds(kstareceirt)
        else:
            self._open_old()
        v = self._raw(range(len(self.clist)), *self.offset_samples)
        if len(self.missing) == len(self.clist): raise ValueError(f'no data of ECEI {dev}')
        self.offset, self.offstd = np.median(v, axis=1), np.std(v, axis=1)

    # ---- the three sources : time base (self.segs : first sample, last + 1, time of the first one), positions, offset time
    def _set_time(self, t0, dt, n):
        self.fs = round(1/dt/1000)*1000.0
        self.segs = [(0, int(n), float(t0))]
        i1, i2 = self.samples(OFFSET)
        if i2 - i1 < 10: raise ValueError(f'no ECEI {self.dev} data before the plasma, for the offset')
        self.offset_samples = i1, i2

    def _open_rt(self):
        self.source, self.path, self.scale = 'hdf5', '{}', 1e-6
        with h5py.File(self.fname, 'r') as f:
            t = f['TIME']
            self._set_time(t[0], t[1] - t[0], len(t))
            pos = [[f[c].attrs[k] if c in f else np.nan for k in ('RPOS', 'ZPOS')] for c in self.clist]
        self.R, self.z = np.array(pos, dtype=float).T

    def _open_mds(self, kstareceirt):
        self.source = 'MDSplus'
        dev = self.dev
        def base(m):
            for c in self.clist: # the first one that has data
                try:
                    return np.asarray(m.get(f'_t = dim_of(\\{c}:FOO); [_t[0], _t[1], size(_t)]', kstareceirt.ECEI_TREE), float)
                except Exception as e:
                    if 'NODATA' not in repr(e): raise
            raise ValueError(f'no data of ECEI {dev}')
        t = kio.parallel(self.shot, [base])[0]
        if not isinstance(t, np.ndarray): raise ValueError(f'ECEI {dev} of {self.shot} : no hdf5 file, and MDSplus : {t}')
        self._set_time(t[0], t[1] - t[0], t[2])
        try:
            k = kstareceirt.KstarEceiRemote(self.shot, self.clist) # positions
            k.disconnect()
            self.R, self.z = np.array(k.rpos, float), np.array(k.zpos, float)
        except Exception as e:
            if 'NODATA' not in repr(e): raise
            self._nominal_positions(kstareceirt)

    def _nominal_positions(self, kstareceirt):
        """No operation parameters in the tree (e.g. 41091) : positions of NOMINAL and the TF current of the shot."""
        tf = kio.parallel(self.shot, [lambda m: m.signal('PCITFMSRD', dt=0.1)])[0]
        if not isinstance(tf, tuple): raise ValueError(f'no positions of ECEI {self.dev} : no parameters in the tree, no TF current')
        itf = abs(float(np.median(tf[1])))
        lo, sf, sz = NOMINAL[self.dev]
        k = kstareceirt.KstarEceiRemote.__new__(kstareceirt.KstarEceiRemote) # only for its beam_path, no connection
        k.shot, k.dev, k.sf, k.sz = self.shot, self.dev, sf, sz
        v, f = np.divmod(np.arange(len(self.clist)), NCOL)
        R = kio.FCE_PER_T*kio.BT_PER_A*itf*kio.R0/(f*0.9 + 2.6 + lo)
        self.R = min((R, 2*R), key=lambda r: abs(np.mean(r) - kio.R0)) # O-mode or 2nd harmonic X-mode : the one in the plasma
        self.z = np.array([k.beam_path(r, i + 1)[0] for r, i in zip(self.R, v)])
        self.approx_pos = True

    def _open_old(self):
        import kstarecei
        try:
            k = kstarecei.KstarEcei(self.shot, self.clist)
        except FileNotFoundError:
            raise ValueError(f'no hdf5 file ECEI.{self.shot:06d}.{self.dev}{"FS" if self.shot < 19392 else ""}.h5') from None
        self.source, self.fname, self.path, self.scale = 'hdf5', k.fname, 'ECEI/{}/Voltage', 1e-4
        self.R, self.z, self.fs = np.array(k.rpos, float), np.array(k.zpos, float), float(k.fs)
        t, _, _, o1, o2 = k.time_base((-1e3, 1e3)) # all samples; the time can have gaps
        with h5py.File(self.fname, 'r') as f:
            n = next((f[self.path.format(c)].shape[0] for c in self.clist if self._has(f, c)), 0)
        t = t[:n]
        if n == 0: raise ValueError(f'no data of ECEI {self.dev}')
        cut = np.flatnonzero(np.diff(t) > 1.5/self.fs) + 1
        self.segs = [(int(a), int(b), float(t[a])) for a, b in zip(np.r_[0, cut], np.r_[cut, len(t)])]
        self.offset_samples = o1, min(o2 + 1, n)

    def _has(self, f, c):
        """True if the file has the channel (the old files link to other files, which can be absent)."""
        try:
            return self.path.format(c) in f and f[self.path.format(c)] is not None
        except (KeyError, OSError):
            return False

    # ---- samples
    def samples(self, trange):
        """First and last + 1 sample of a time range; of the part with the longest overlap if the time base has gaps."""
        best = (0, 0)
        for a, b, t0 in self.segs:
            i1, i2 = (int(np.clip(a + round((t - t0)*self.fs), a, b)) for t in trange)
            if i2 - i1 > best[1] - best[0]: best = (i1, i2)
        return best

    def time(self, i1, i2):
        a, _, t0 = next(s for s in self.segs if s[0] <= i1 < s[1])
        return t0 + (np.arange(i1, i2) - a)/self.fs

    def _raw(self, ks, i1, i2):
        ks = list(ks)
        out = np.zeros((len(ks), i2 - i1), dtype=np.float32)
        if self.source == 'hdf5':
            with h5py.File(self.fname, 'r') as f:
                for j, k in enumerate(ks):
                    c = self.clist[k]
                    v = f[self.path.format(c)][i1:i2] if self._has(f, c) else ()
                    if len(v) == i2 - i1: out[j] = v*self.scale
                    else: self.missing.add(c)
            return out
        dt = 0.5/self.fs # half a sample, so that rounding does not change the number of samples
        t = self.time(i1, i2)
        def read(m, c):
            try:
                return np.asarray(m.get(f'setTimeContext({t[0] - dt:.7f},{t[-1] + dt:.7f},*),\\{c}:FOO', 'ECEI'), np.float32)
            finally:
                m.reset_context()
        for j, (k, v) in enumerate(zip(ks, kio.parallel(self.shot, [lambda m, c=self.clist[k]: read(m, c) for k in ks]))):
            if isinstance(v, np.ndarray) and abs(len(v) - len(t)) <= 2:
                n = min(len(v), len(t))
                out[j, :n], out[j, n:] = v[:n], v[n - 1]
            elif re.search('NODATA|NNF', repr(v)): self.missing.add(self.clist[k])
            else: raise ValueError(f'{self.clist[k]} not read from MDSplus : {v if isinstance(v, Exception) else "wrong number of samples"}')
        return out

    def volts(self, ks, i1, i2):
        """Signal without the offset [channel, sample] of the channel indices ks."""
        ks = list(ks)
        return self._raw(ks, i1, i2) - self.offset[ks].astype(np.float32)[:, None]
