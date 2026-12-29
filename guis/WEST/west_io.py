"""Data access of the WEST planning tools, through fluctana's westdata.py.

westdata.WestData reads every time signal from the hdf5 file if it exists, otherwise
from IMAS with imas_west (on the WEST altair server):
  signal()      one channel        (Ip, Bt, ne, P_Ohm, P_rad_core, q_axis, W_MHD, R_axis, ...)
  channels()    several channels   (P_LH1-2, SECE01-25) with their R positions
  equilibrium() profiles and 2D data (q, R_IN, R_OUT, PSI, wall) with westdata.get_eq :
                hdf5 group EQ_{occ}, or the equilibrium and wall IDS with imas_west
  fece_coverage() time segments of the fast ECE (acquired in pieces), from its time only

Times are in seconds after the WEST t_offset (32.2 s), as in westdata. By default the whole
shot is read (TR_ALL). Flag values are turned into NaN (clean()): ECE Te <= -999 eV
('no data') and LH power below -0.1 MW (about -3.28 MW when the launcher is off).
"""
import contextlib
import io
import os
import sys

import h5py
import numpy as np

for _path in ('/Users/mjchoi/Work/fluctana/dev/', '/home/MC046016/fluctana/'):    # local machine, altair
    if os.path.exists(_path) and _path not in sys.path:
        sys.path.insert(0, _path)
import westdata as wd                                   # noqa: E402

T_OFFSET = 32.2
TR_ALL = (-1.0, 1e4)          # [s] whole shot (westdata keeps only the samples that exist)
# (channel name prefix, lowest valid value) : values below it are flags, not data
FLAGS = (('SECE', -999.0), ('FECE', -999.0), ('ECE', -999.0), ('P_LH', -1e5))


def clean(clist, data):
    """data [nch, nt] as float, with the flag values of FLAGS replaced by NaN."""
    data = np.array(data, dtype=float)
    for i, c in enumerate(clist):
        for prefix, low in FLAGS:
            if c.startswith(prefix):
                row = data[i]
                row[row <= low] = np.nan
                break
    return data


def _quiet(fn, *a, _loud=False, **k):
    """Call fn without the progress messages of westdata (unless _loud); the other keyword
    arguments, e.g. verbose=0 of WestData.get_data, are passed on to fn."""
    if _loud:
        return fn(*a, **k)
    with contextlib.redirect_stdout(io.StringIO()):
        return fn(*a, **k)


def channels(shot, clist, trange=TR_ALL, tree=None, pos_trange=None, verbose=False):
    """WestData of clist (e.g. ['P_LH1-2'], ['SECE01-25']) in trange.
    Returns dict(time, data [nch, nt], clist, rpos) or None if nothing could be read.
    pos_trange : time window of the channel positions read from IMAS (ECE), default trange."""
    try:
        D = _quiet(wd.WestData, shot, list(clist), tree=tree, trange=list(pos_trange or trange),
                   t_offset=T_OFFSET, _loud=verbose)
        if not D.clist:
            return None
        _quiet(D.get_data, trange=list(trange), verbose=1 if verbose else 0, _loud=verbose)
    except Exception as e:                      # no data in trange, unknown channel, IMAS error ...
        if verbose:
            print(f'west_io: {shot} {clist}: {e}')
        return None
    if D.data is None:
        return None
    return dict(time=np.asarray(D.time), data=clean(D.clist, D.data), clist=list(D.clist), rpos=np.asarray(D.rpos))


def signal(shot, cname, trange=TR_ALL, tree=None, verbose=False):
    """(time, data) of one channel, or None."""
    d = channels(shot, [cname], trange, tree, verbose=verbose)
    return None if d is None else (d['time'], d['data'][0])


def mean(shot, cname, trange, tree=None):
    """Average of one channel in trange (nan if there is no data)."""
    s = signal(shot, cname, trange, tree)
    return float(np.nanmean(s[1])) if s is not None and len(s[1]) else np.nan


def equilibrium(shot, occ=1, verbose=False):
    """Equilibrium profiles and 2D data from westdata.get_eq (hdf5 group EQ_{occ}, otherwise IMAS) :
    dict(TIME, R, Z, PSI, PSI_BND, RHO_TOR, Q, R_IN, R_OUT, WALL_R, WALL_Z, occ), or None."""
    try:
        eq = _quiet(wd.get_eq, shot, occ=occ, t_offset=T_OFFSET, _loud=verbose)
    except Exception as e:
        if verbose:
            print(f'west_io: equilibrium {shot}: {e}')
        return None
    if eq is not None:
        eq['occ'] = eq.pop('OCCURRENCE')
    return eq


def time_segments(t):
    """[(t0, t1), ...] of a time vector with gaps (a gap : a step > 2 x the median step)."""
    t = np.asarray(t, float)
    t = t[np.isfinite(t)]
    if len(t) < 2:
        return []
    dt = np.diff(t)
    cut = np.where(dt > 2 * np.median(dt))[0]
    return [(float(t[a]), float(t[b])) for a, b in zip(np.r_[0, cut + 1], np.r_[cut, len(t) - 1]) if b > a]


def fece_coverage(shot, verbose=False):
    """Time segments [(t0, t1), ...] [s] of the fast ECE (FECE channels, ece occurrence 1), read from the time
    only (FECE01/TIME of the hdf5 file, or 'ece/time' of occurrence 1 with imas_west); [] if there is no
    FECE, None if it could not be read."""
    fn = '{:s}{:06d}/WEST.{:06d}.h5'.format(wd.WEST_PATH, shot, shot)
    try:
        if os.path.exists(fn):
            with h5py.File(fn, 'r') as f:
                if 'FECE01' in f:
                    return time_segments(f['FECE01/TIME'][:])
        if getattr(wd, 'iw', None) is None:
            return []
        with contextlib.redirect_stderr(io.StringIO()):     # partialGet prints a traceback for an empty occurrence
            t = _quiet(wd.iw.partialGet, shot, 'ece/time', imas_occurrence=1, _loud=verbose)
        return [] if t is None else time_segments(np.asarray(t, float) - T_OFFSET)
    except Exception as e:
        if verbose:
            print(f'west_io: FECE coverage {shot}: {e}')
        return None
