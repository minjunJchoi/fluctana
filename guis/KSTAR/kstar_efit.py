#!/usr/bin/env python
"""KSTAR EFIT equilibria for the HCD planner : MDSplus EFIT tree -> g-file -> geqdsk_dk.

The g-file of a time slice is written from the EFIT tree nodes with the layout of fluctana's
geqdsk_dk_MDS.py (same nodes, same format) into data/EFIT/<tree>/g<shot>.<ms> next to this file and read back with
geqdsk_dk of fluctana/dev/analysis/geqdsk_dk3.py. A g-file already written is not written again.
On the KSTAR server (/EFIT/EFIT_RUN/EFITDATA_<year>/<tree>/EXP<shot>/ exists) those g-files are read
directly (as check_kstar_plasma_control.py).

All the slices of a shot are read in one go (about 1 s for EFIT01 with a 129 x 129 grid) and kept in
memory ; time traces of the EFIT scalars (q95, betaN, li, W_MHD, shape) come from the same tree.
A slice is written to its g-file once per Efit object (a new reading of the tree writes it again).
"""
import bisect
import collections
import contextlib
import io
import os
import threading

import numpy as np

import kstar_io as kio                 # (sets sys.path for fluctana)
from geqdsk_dk3 import geqdsk_dk

KSTAR_DIR = os.path.dirname(os.path.abspath(__file__))        # data/ next to this file
GCACHE = os.path.join(KSTAR_DIR, 'data', 'EFIT')
EFIT_TREES = ('EFIT01', 'EFIT02', 'EFIT03', 'EFIT04', 'EFIT05', 'EFITRT1', 'EFITRT2')
# nodes of the g-file (geqdsk_dk_MDS.py)
GNODES = ('gtime', 'bdry', 'cpasma', 'ffprim', 'fpol', 'lim', 'limitr', 'mh', 'mw', 'nbdry', 'pprime', 'pres',
          'psirz', 'qpsi', 'rgrid1', 'rmaxis', 'rzero', 'ssibry', 'ssimag', 'xdim', 'zdim', 'zmaxis', 'zmid')
# EFIT scalars with their own time base (a-file quantities)
SCALARS = ('bcentr', 'q95', 'betan', 'betap', 'li', 'wmhd', 'aminor', 'kappa', 'tritop', 'tribot')
NCACHE = 60                            # geqdsk_dk objects kept in memory per shot


def shot_to_year(shot):
    """Campaign year of a shot (check_kstar_plasma_control.py)."""
    thresholds = [6393, 8225, 9427, 11723, 14942, 17356, 19392, 21779, 24100, 27400, 30540, 32810, 34822, 37700, 40984]
    years = [2011, 2012, 2013, 2014, 2015, 2016, 2017, 2018, 2019, 2020, 2021, 2022, 2023, 2024, 2025, 2026]
    return years[bisect.bisect_right(thresholds, shot)]


def local_gdir(shot, tree):
    """Directory of the g-files on the KSTAR server, or None."""
    d = f'/EFIT/EFIT_RUN/EFITDATA_{shot_to_year(shot):d}/{tree}/EXP{shot:06d}/'
    return d if os.path.isdir(d) else None


def time_scale(tree):
    """EFIT times are in ms, except the real-time EFIT (s) (geqdsk_dk_MDS.py)."""
    return 1.0 if tree.upper().startswith('EFITRT') else 1e-3


class Efit:
    """EFIT of one shot : scalar time traces (self.sc) and the equilibrium of a time slice (geq)."""

    def __init__(self, shot, tree='EFIT01', mds=None):
        self.shot, self.tree = int(shot), tree.upper()
        ts = time_scale(self.tree)
        self.local = local_gdir(self.shot, self.tree)
        self.g, self.sc, self.notes = {}, {}, []
        own = mds is None
        m = kio.Mds(self.shot) if own else mds
        try:
            try:
                m.open(self.tree)
            except Exception as e:
                raise FileNotFoundError(f'#{self.shot}: no {self.tree} tree ({e})')
            # gtime first : an empty tree stops here (reading some nodes of an empty EFIT tree, e.g. \nbdry
            # of EFIT05 #43450, ends the server connection)
            try:
                self.g['gtime'] = np.asarray(m.get('\\gtime', self.tree))
            except Exception as e:
                raise FileNotFoundError(f'#{self.shot}: {self.tree} has no data ({e})')
            nodes = GNODES if self.local is None else ('gtime', 'rmaxis', 'zmaxis', 'cpasma')
            for k in nodes[1:] if nodes[0] == 'gtime' else nodes:
                try:
                    self.g[k] = np.asarray(m.get('\\' + k, self.tree))
                except Exception:
                    self.g[k] = None
            for k in SCALARS:
                try:
                    v = np.asarray(m.get('\\' + k, self.tree), float).ravel()
                    t = np.asarray(m.get(f'dim_of(\\{k})', self.tree), float).ravel() * ts
                    if v.size and v.size == t.size:
                        self.sc[k] = (t, v)
                except Exception:
                    pass
        finally:
            if own:
                m.close()
        if self.g.get('gtime') is None or not np.size(self.g['gtime']):
            raise FileNotFoundError(f'#{self.shot}: {self.tree} has no data')
        self.time = np.asarray(self.g['gtime'], float).ravel() * ts
        if self.local is None:
            missing = [k for k in GNODES if self.g.get(k) is None]
            if missing:
                raise FileNotFoundError(f"#{self.shot}: {self.tree} without {', '.join(missing)}")
        else:                                  # g-files of the KSTAR server : their times
            files = sorted(f for f in os.listdir(self.local) if f.split('.')[0] == f'g{self.shot:06d}')
            self.files = {int(f.split('.')[-1]) * 1e-3: os.path.join(self.local, f) for f in files}
        for k, key, sc in (('rmaxis', 'rmaxis', 1.0), ('zmaxis', 'zmaxis', 1.0), ('cpasma', 'ip', -1e-6)):
            v = self.g.get(k)
            if v is not None and np.size(v) == self.time.size:
                self.sc[key] = (self.time, np.asarray(v, float).ravel() * sc)
        if 'wmhd' in self.sc:
            self.sc['wmhd'] = (self.sc['wmhd'][0], self.sc['wmhd'][1] * 1e-3)      # [J] -> [kJ]
        if 'bcentr' in self.sc:
            self.sc['bt'] = (self.sc['bcentr'][0], np.abs(self.sc['bcentr'][1]))
        if 'tritop' in self.sc and 'tribot' in self.sc and self.sc['tritop'][0].size == self.sc['tribot'][0].size:
            self.sc['delta'] = (self.sc['tritop'][0], 0.5 * (self.sc['tritop'][1] + self.sc['tribot'][1]))
        self._geq = collections.OrderedDict()
        self._written = set()

    # ------------------------------------------------------------ time slices
    def index(self, t):
        """Index of the slice nearest to t ; None if t is outside the EFIT times (more than 3 steps away)."""
        T = self.time
        if self.local is not None:
            T = np.array(sorted(self.files)) if self.files else np.array([])
        if not T.size:
            return None
        i = int(np.argmin(np.abs(T - t)))
        step = float(np.median(np.diff(T))) if T.size > 1 else 0.1
        return i if abs(T[i] - t) <= max(0.05, 3 * step) else None

    def slice_time(self, i):
        return sorted(self.files)[i] if self.local is not None else float(self.time[i])

    def scalar(self, key, t):
        """EFIT scalar at time t (linear interpolation) ; NaN outside its times."""
        s = self.sc.get(key)
        if s is None or not s[0].size or t < s[0][0] - 0.05 or t > s[0][-1] + 0.05:
            return np.nan
        return float(np.interp(t, *s))

    def gfile(self, i):
        """Path of the g-file of slice i, written from the tree data read by this object (written again
        by a new Efit object : EFIT may have been run again since)."""
        if self.local is not None:
            return self.files[sorted(self.files)[i]]
        ms = int(round(self.time[i] * 1000))
        path = os.path.join(GCACHE, self.tree, f'g{self.shot:06d}.{ms:05d}')
        if i not in self._written:
            os.makedirs(os.path.dirname(path), exist_ok=True)
            tmp = path + f'.tmp{os.getpid()}.{threading.get_ident()}'
            self._write(i, tmp)
            os.replace(tmp, path)
            self._written.add(i)
        return path

    def geq(self, t):
        """(time [s], geqdsk_dk) of the slice nearest to t ; (None, None) outside the EFIT times or if
        that slice cannot be read."""
        i = self.index(t)
        if i is None:
            return None, None
        if i in self._geq:
            self._geq.move_to_end(i)
            return self.slice_time(i), self._geq[i]
        try:
            path = self.gfile(i)
            with contextlib.redirect_stdout(io.StringIO()):     # 'plasma boundary has problems' etc.
                geq = geqdsk_dk(filename=path)
        except Exception as e:
            self.notes.append(f'{self.tree} {self.slice_time(i):.3f} s: {type(e).__name__}: {e}')
            geq = None
        self._geq[i] = geq
        while len(self._geq) > NCACHE:
            self._geq.popitem(last=False)
        return self.slice_time(i), geq

    def _write(self, i, path):
        """g-file of slice i, as geqdsk_dk_MDS.mds_geqdsk."""
        g = self.g

        def s(k):
            return float(np.ravel(g[k])[i]) if np.size(g[k]) > 1 else float(np.ravel(g[k])[0])

        def block(f, a):
            a = np.ravel(np.asarray(a, float))
            for j in range(0, len(a), 5):
                f.write(''.join('%16.9e' % x for x in a[j:j + 5]) + '\n')

        ms = int(round(self.time[i] * 1000))
        nw, nh = int(s('mw')), int(s('mh'))
        bc = self.scalar('bcentr', self.time[i]) if 'bcentr' in self.sc else 0.0
        bc = bc if np.isfinite(bc) else float(self.sc['bcentr'][1][np.argmin(np.abs(self.sc['bcentr'][0] - self.time[i]))])
        rmaxis, zmaxis, simag, sibry = s('rmaxis'), s('zmaxis'), s('ssimag'), s('ssibry')
        with open(path, 'w') as f:
            f.write('%s  #%08d%08dms                       0' % (self.tree, self.shot, ms) + '%4i%4i\n' % (nw, nh))
            f.write(''.join('%16.9e' % x for x in (s('xdim'), s('zdim'), s('rzero'), s('rgrid1'), s('zmid'))) + '\n')
            f.write(''.join('%16.9e' % x for x in (rmaxis, zmaxis, simag, sibry, bc)) + '\n')
            f.write(''.join('%16.9e' % x for x in (s('cpasma'), simag, 0, rmaxis, 0)) + '\n')
            f.write(''.join('%16.9e' % x for x in (zmaxis, 0, sibry, 0, 0)) + '\n')
            for k in ('fpol', 'pres', 'ffprim', 'pprime'):
                block(f, g[k][i][:nw])
            block(f, np.asarray(g['psirz'][i])[:nw, :nh])
            block(f, g['qpsi'][i][:nw])
            nb, nl = int(s('nbdry')), int(s('limitr'))
            f.write('%4i%4i\n' % (nb, nl))
            block(f, np.asarray(g['bdry'][i])[:nb, :2])
            lim = np.asarray(g['lim'])
            block(f, (lim[i] if lim.ndim == 3 else lim)[:nl, :2])


# ---------------------------------------------------------------- helpers on a geqdsk_dk object
def psin(geq, R, Z):
    """Normalised poloidal flux at (R, Z) (arrays of the same shape)."""
    R, Z = np.broadcast_arrays(np.asarray(R, float), np.asarray(Z, float))
    return geq._psi_spline_normal(R.ravel(), Z.ravel(), grid=False).reshape(R.shape)


def midplane(geq, n=401):
    """Mid-plane (Z = Z_axis) cut inside the LCFS : R, psi_N, q (the part connected to the axis)."""
    r = geq.data['r'][0]
    z0 = float(geq.get('zmaxis'))
    R = np.linspace(r.min(), r.max(), n)
    pn = psin(geq, R, np.full_like(R, z0))
    i0 = int(np.argmin(np.abs(R - float(geq.get('rmaxis')))))
    lo = i0
    while lo > 0 and pn[lo - 1] <= 1.0:
        lo -= 1
    hi = i0
    while hi < n - 1 and pn[hi + 1] <= 1.0:
        hi += 1
    R, pn = R[lo:hi + 1], np.clip(pn[lo:hi + 1], 0, 1)
    q = np.interp(pn, geq.get('psi_normal'), geq.get('qpsi'))
    return R, pn, q


def flux_grid(geq):
    """(R, Z, psi_N[Z, R]) on the EFIT grid, for contour plots (as check_kstar_plasma_control.py)."""
    r, z = geq.data['r'][0], geq.data['z'][0]
    return r, z, geq._psi_spline_normal(r, z).T
