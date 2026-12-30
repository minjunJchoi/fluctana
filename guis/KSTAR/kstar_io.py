#!/usr/bin/env python
"""KSTAR data access (MDSplus) for the HCD planner (kstar_hcd_gui.py) and the viewers kstar_bes_gui.py and kstar_ecei_gui.py
(ECE, Mirnov coils and the signals of the Timeline tab : second half of this file).

Signal names, scales and channel positions follow fluctana/dev, two folders above this file (another path : $FLUCTANA_DIR):
  analysis/check_kstar_plasma_control.py  time traces (Ip, Bt, NBI, ECH, ne, D-alpha, ...)
  analysis/check_profile.py               profiles: ECE Te, TS Te / ne, CES Ti / Vt
  kstarmds.py                             ECE position <ch>:RPOS2ND and offset (mean over -0.5..-0.1 s),
                                          CES position CES_RTnn [mm], TS position kstardata/ts_pos.py
The server is $MDSPLUS_SERVER, as for fluctana (through the ssh tunnel : localhost:8005).
A read job uses several connections in parallel (N_WORKERS), one per thread : all the 76 ECE channels
of a shot, decimated to ECE_DT by the server, take about 2 s.

Units returned : time [s], Ip [MA], Bt [T], powers [MW], ne [1e19 m-3], Te / Ti [keV], Vt [km/s], R [m].
"""
import os
import queue
import sys
import threading

import numpy as np
from scipy import signal

HERE = os.path.dirname(os.path.abspath(__file__))              # fluctana/dev/guis/KSTAR
FLUCTANA = os.environ.get('FLUCTANA_DIR', os.path.dirname(os.path.dirname(HERE)))
# geqdsk_dk3.py : in analysis (not in git), else the same file in examples (a new clone)
for _p in (FLUCTANA, os.path.join(FLUCTANA, 'analysis'), os.path.join(FLUCTANA, 'examples')):
    if os.path.isdir(_p) and _p not in sys.path:
        sys.path.append(_p)
from kstardata import mc_pos # fluctana

MDSPLUS_SERVER = os.environ.get('MDSPLUS_SERVER', 'mdsr.kstar.kfe.re.kr:8005')
N_WORKERS = 8                             # connections of a parallel read (one per thread)
ECE_DT = 0.001                            # [s] ECE samples kept for the whole shot (server decimation)
R0 = 1.8                                  # [m] reference radius of Bt (EFIT RZERO)
BT_PER_A = 2e-7 * 16 * 56 / R0            # [T/A] vacuum Bt at R0 per TF current (16 coils x 56 turns)
FCE_PER_T = 1.602176634e-19 / (2 * np.pi * 9.1093837e-31) * 1e-9     # [GHz/T] electron cyclotron frequency


def ec_resonance(bt, f, harm):
    """Major radius [m] of the cold EC resonance of harmonic harm at f [GHz] for the vacuum field
    Bt(R) = bt * R0 / R (no Doppler or relativistic shift)."""
    return harm * FCE_PER_T * abs(bt) * R0 / f if f > 0 else np.nan

# ---------------------------------------------------------------- heating systems
NBI = ('1A', '1B', '1C', '2A', '2B', '2C')                       # ion sources (beam lines)
NBI_NODE = {'1A': 'NB11', '1B': 'NB12', '1C': 'NB13', '2A': 'NB2A', '2B': 'NB2B', '2C': 'NB2C'}
EC_SYS = (1, 2, 3, 4, 5, 6)                                       # gyrotron systems EC1..EC6

# time traces : key -> (node, tree, scale, resampling dt [s]); as check_kstar_plasma_control.py
TRACES = {
    'ip': ('PCRC03', 'KSTAR', -1e-6, 0.01),             # [MA]
    'ip_ref': ('SYTIPREFA', 'KSTAR', -1e-6, 0.01),      # [MA] PCS reference
    'bt': ('PCITFMSRD', 'KSTAR', BT_PER_A, 0.01),       # TF current [A] -> vacuum Bt [T] at R0
    'ne': ('NE_TCI01', 'KSTAR', 1.0, 0.005),            # [1e19 m-3] TCI line average
    'da': ('POL_HA59:FOO', 'KSTAR', -1.0, 0.0005),      # D-alpha [a.u.]
    'vloop': ('PCLV23', 'KSTAR', -1.0, 0.01),           # [V]
    'wdia': ('WTOT_DLM03', 'KSTAR', 1.0, 0.01),         # [kJ] diamagnetic
}
for _s in NBI:
    TRACES[f'pnb_{_s.lower()}'] = (f'{NBI_NODE[_s]}_PNB', 'KSTAR', 1.0, 0.005)   # [MW]
    TRACES[f'vnb_{_s.lower()}'] = (f'{NBI_NODE[_s]}_VG1', 'KSTAR', 1.0, 0.005)   # [kV] = full beam energy [keV]
for _n in EC_SYS:
    TRACES[f'pec{_n}'] = (f'EC{_n}_PWR', 'KSTAR', 1e-3, 0.005)                   # [kW] -> [MW]


def _dec(v):
    """Decode MDSplus strings (bytes, arrays of bytes) and strip them."""
    if isinstance(v, bytes):
        return v.decode(errors='replace').strip()
    if isinstance(v, str):
        return v.strip()
    if isinstance(v, np.ndarray) and v.dtype.kind in 'SU':
        v = [x.decode(errors='replace') if isinstance(x, bytes) else str(x) for x in v.ravel()]
        return ' '.join(x.strip() for x in v).strip()
    return v


def _float(v):
    try:
        x = float(np.ravel(v)[0])
        return x if np.isfinite(x) else np.nan
    except (TypeError, ValueError, IndexError):
        return np.nan


class Mds:
    """One MDSplus connection for one shot; a tree is opened when a read needs it."""

    def __init__(self, shot, server=None):
        from MDSplus import Connection
        self.shot = int(shot)
        self.c = Connection(server or MDSPLUS_SERVER)
        self.tree = None

    def open(self, tree):
        if tree != self.tree:
            self.close_tree()
            self.c.openTree(tree, self.shot)
            self.tree = tree

    def close_tree(self):
        if self.tree is not None:
            try:
                self.c.closeTree(self.tree, self.shot)
            except Exception:
                pass
            self.tree = None

    def alive(self):
        """False if the server connection no longer answers."""
        try:
            self.c.get('1')
            return True
        except Exception:
            return False

    def close(self):
        self.close_tree()
        try:
            self.c.disconnect()
        except Exception:
            pass

    def __enter__(self):
        return self

    def __exit__(self, *exc):
        self.close()

    def get(self, expr, tree='KSTAR'):
        self.open(tree)
        return self.c.get(expr).data()

    def value(self, expr, tree='KSTAR', default=None):
        """Data of an expression (strings decoded); default if it cannot be read."""
        try:
            return _dec(self.get(expr, tree))
        except Exception:
            return default

    def signal(self, node, tree='KSTAR', dt=0.01, scale=1.0):
        """(time [s], data * scale) of a node, resampled at dt [s] over its own time range
        (dt = 0 : the stored samples); None if the node has no data."""
        n = '\\' + node
        try:
            self.open(tree)
            if dt:
                t1, t2 = np.asarray(self.c.get(f'_t = dim_of({n}); [minval(_t), maxval(_t)]').data(), float)
                if not t2 > t1:
                    return None
                src = f'resample({n},{t1:.6f},{t2:.6f},{dt:g})'
            else:
                src = n
            v = np.asarray(self.c.get(src).data(), float).ravel()
            t = np.asarray(self.c.get(f'dim_of({src})').data(), float).ravel()
        except Exception:
            return None
        if v.size == 0 or v.size != t.size:
            return None
        return t, v * scale

    def ctx_signal(self, node, dt=0.01, tree='KSTAR'):
        """Signal decimated by the server with setTimeContext (as kstarmds.py for ECE)."""
        n = '\\' + node
        try:
            self.open(tree)
            v = np.asarray(self.c.get(f'setTimeContext(*,*,{dt:g}),{n}').data(), float).ravel()
            t = np.asarray(self.c.get(f'setTimeContext(*,*,{dt:g}),dim_of({n})').data(), float).ravel()
        except Exception:
            return None
        finally:
            self.reset_context()
        if v.size == 0 or v.size != t.size:
            return None
        return t, v

    def in_range(self, node, trange, dt=None, tree='KSTAR', uniform=False):
        """time [s], data of a node in a time range, dt [s] : reduced by the server (None : all samples). uniform : time from the
        first and the last sample, for long signals. The server can ignore the time range and send all samples (ECE of old shots,
        e.g. 13728 and 18945, and their Mirnov coils), so the time is checked and only the samples of the range are read."""
        n = '\\' + node
        ctx = f'setTimeContext({trange[0]:.7f},{trange[1]:.7f},{f"{dt:g}" if dt else "*"}),'
        try:
            if uniform:
                t1, t2, num = np.asarray(self.get(f'{ctx}_t = data(dim_of({n})), [_t[0], _t[size(_t) - 1], size(_t)]', tree), float)
                t = np.linspace(t1, t2, int(num))
            else:
                t = np.asarray(self.get(f'{ctx}dim_of({n})', tree), float).ravel()
            tol = 1.5*(t[-1] - t[0])/max(1, len(t) - 1) # one sample more at the ends is allowed
            if t[0] >= trange[0] - tol and t[-1] <= trange[1] + tol:
                y = np.asarray(self.get(ctx + n, tree), float).ravel()
            else:
                i1, i2 = np.searchsorted(t, (trange[0] - 1e-9, trange[1] + 1e-9))
                if i2 - i1 < 2: raise ValueError(f'no {node} data in {trange[0]:g}-{trange[1]:g} s')
                t, y = t[i1:i2], np.asarray(self.get(f'{ctx}_y = data({n}), _y[{i1} : {i2 - 1}]', tree), float).ravel()
        finally:
            self.reset_context()
        if len(t) != len(y): raise ValueError(f'{node} : {len(t)} times, {len(y)} samples')
        return t, y

    def reset_context(self):
        try:
            self.c.get('setTimeContext()')
        except Exception:
            pass

    def rows(self, nodes, tree='KSTAR', time_node=None):
        """Data of nodes that share one time base : (time, array [len(nodes), nt]) with NaN rows for the
        nodes without data; None if no node has data. One bracket query, else one query per node."""
        self.open(tree)
        try:
            a = np.asarray(self.c.get('[' + ','.join('\\' + n for n in nodes) + ']').data(), float)
            a = a.reshape(len(nodes), -1)
            t = np.asarray(self.c.get(f'dim_of(\\{time_node or nodes[0]})').data(), float).ravel()
            if t.size == a.shape[1]:
                return t, a
        except Exception:
            pass
        data, t = [None] * len(nodes), None
        for i, n in enumerate(nodes):
            try:
                data[i] = np.asarray(self.c.get('\\' + n).data(), float).ravel()
                if t is None:
                    t = np.asarray(self.c.get(f'dim_of(\\{n})').data(), float).ravel()
                    if t.size != data[i].size:
                        t, data[i] = None, None
            except Exception:
                data[i] = None
        if t is None:
            return None
        out = np.full((len(nodes), t.size), np.nan)
        for i, v in enumerate(data):
            if v is not None and v.size == t.size:
                out[i] = v
        return t, out


def parallel(shot, tasks, nworkers=N_WORKERS):
    """Run fn(mds) for each fn of tasks with nworkers connections in parallel; results in the order of
    tasks (an exception is returned in place of the result of a task that failed). A worker whose
    connection died with a task that failed (None or an exception) opens a new one for the next tasks."""
    results = [None] * len(tasks)
    q = queue.Queue()
    for i, fn in enumerate(tasks):
        q.put((i, fn))
    errors = []

    def worker():
        try:
            m = Mds(shot)
        except Exception as e:           # no connection : the other workers take the tasks
            errors.append(e)
            return
        try:
            while True:
                try:
                    i, fn = q.get_nowait()
                except queue.Empty:
                    break
                try:
                    results[i] = fn(m)
                except Exception as e:
                    results[i] = e
                if (results[i] is None or isinstance(results[i], Exception)) and not m.alive():
                    m.close()
                    try:
                        m = Mds(shot)
                    except Exception as e:
                        errors.append(e)
                        return
        finally:
            m.close()

    threads = [threading.Thread(target=worker, daemon=True) for _ in range(max(1, min(nworkers, len(tasks))))]
    for th in threads:
        th.start()
    for th in threads:
        th.join()
    if errors and len(errors) == len(threads):
        raise ConnectionError(f'MDSplus server {MDSPLUS_SERVER}: {errors[0]} (ssh tunnel open?)')
    return results


# ---------------------------------------------------------------- diagnostics
def ece_names(shot):
    return [f'ECE{i:02d}' for i in range(1, 49 if shot <= 14386 else 77)]


def ece_positions(m):
    """(channel names, R [m]) of the ECE (2nd harmonic cold resonance, <ch>:RPOS2ND). Shots without stored positions
    (e.g. 22663, 23359, 26004) : calculated by ece_resonance."""
    names = ece_names(m.shot)
    try:
        R = np.asarray(m.get('[' + ','.join(f'\\{c}:RPOS2ND' for c in names) + ']'), float)
        R = R.reshape(len(names), -1)[:, 0]
    except Exception:
        R = np.full(len(names), np.nan)
        for i, c in enumerate(names):
            R[i] = _float(m.value(f'\\{c}:RPOS2ND'))
    lost = ~np.isfinite(R)
    if lost.any():
        calc = ece_resonance(m, names)
        R = np.where(lost, calc, R)
        n = int(np.isfinite(R[lost]).sum())
        if n > 0:
            print(f'ECE of {m.shot} : no stored position of {n} channels, calculated from <ch>:FREQ and the TF current')
    return names, R


def ece_resonance(m, names):
    """R [m] of the 2nd harmonic cold resonance from the frequency <ch>:FREQ [GHz] and the TF current (median of 0-5 s, vacuum
    field); NaN if they cannot be read. 1-3 mm smaller than the stored RPOS2ND (13728, 18945, 28330, 30291, 37389)."""
    tf = m.signal('PCITFMSRD', dt=0.1)
    on = (tf[0] > 0) & (tf[0] < 5) if tf is not None else np.zeros(1, bool)
    if not on.any():
        return np.full(len(names), np.nan)
    try:
        f = np.asarray(m.get('[' + ','.join(f'\\{c}:FREQ' for c in names) + ']'), float).reshape(len(names), -1)[:, 0]
    except Exception:
        f = np.array([_float(m.value(f'\\{c}:FREQ')) for c in names])
    bt = BT_PER_A * float(np.median(tf[1][on]))
    return np.array([ec_resonance(bt, x, 2) for x in f])


def ece_assemble(names, R, series):
    """ECE of a shot from the channel series (time, raw [eV]) read with ctx_signal : dict(time, R, Z,
    names, te [keV] [nch, nt], float32) sorted by R ; offset = mean over -0.5..-0.1 s (as kstarmds.py).
    Channels without data or position are left out ; None if no channel is left."""
    ch = [(n, r, s) for n, r, s in zip(names, R, series)
          if isinstance(s, tuple) and np.isfinite(r) and r > 0 and s[0].size > 10]
    if not ch:
        return None
    tb = max((s[0] for _, _, s in ch), key=len)                  # common time base : the longest one
    te = np.empty((len(ch), tb.size), np.float32)
    for i, (_, _, s) in enumerate(ch):
        same = s[0].size == tb.size and np.allclose(s[0], tb)
        v = s[1] if same else np.interp(tb, s[0], s[1], left=np.nan, right=np.nan)
        pre = (s[0] >= -0.5) & (s[0] <= -0.1)
        off = float(np.nanmean(s[1][pre])) if pre.any() else 0.0
        te[i] = (v - off) * 1e-3
    o = np.argsort([r for _, r, _ in ch])
    return dict(time=tb, R=np.array([ch[i][1] for i in o]), Z=np.zeros(len(ch)),
                names=[ch[i][0] for i in o], te=te[o])


def ts_channels(shot):
    ncore, nedge = 14, (13 if shot < 21779 else 17)
    return ([(f'TS_CORE{i}', f'CORE{i}') for i in range(1, ncore + 1)] +
            [(f'TS_EDGE{i}', f'EDGE{i}') for i in range(1, nedge + 1)])


def ts_read(m):
    """Thomson scattering : dict(time, R, names, te [keV], ne [1e19 m-3]) ; None without data."""
    from kstardata import ts_pos
    ch = ts_channels(m.shot)
    pos = ts_pos.get_ts_pos(m.shot)
    out = dict(names=[a for a, _ in ch], R=np.array([pos[a] / 1000.0 for a, _ in ch]), Z=np.zeros(len(ch)))
    ok = False
    for q, key, scale in (('TE', 'te', 1e-3), ('NE', 'ne', 1e-19)):
        r = m.rows([f'{a}:{b}_{q}' for a, b in ch])
        if r is None:
            out[key] = None
            continue
        t, a = r
        out['time'] = t
        out[key] = a * scale
        ok = True
    return out if ok else None


def ces_read(m, prefix='CES'):
    """Charge exchange spectroscopy : dict(time, R, names, ti [keV], ti_err, vt [km/s], vt_err) ;
    None without data. prefix 'CESNN' : the neural-network fit (positions from CES_RTnn)."""
    nch = 32
    idx = [f'{i:02d}' for i in range(1, nch + 1)]
    r = m.rows([f'CES_RT{i}' for i in idx])
    if r is None:
        return None
    R = np.nanmedian(r[1], axis=1) / 1000.0
    out = dict(names=[f'{prefix}_{i}' for i in idx], R=R, Z=np.zeros(nch))
    ok = False
    for q, key in (('TI', 'ti'), ('VT', 'vt')):
        r = m.rows([f'{prefix}_{q}{i}' for i in idx])
        if r is None:
            out[key] = out[key + '_err'] = None
            continue
        out['time'] = r[0]
        out[key] = r[1] * (1e-3 if q == 'TI' else 1.0)
        e = m.rows([f'{prefix}_{q}{i}:ERR_BAR' for i in idx])
        out[key + '_err'] = (e[1] * (1e-3 if q == 'TI' else 1.0)) if e is not None and e[1].shape == r[1].shape else None
        ok = True
    return out if ok else None


def ec_meta(m):
    """EC system data stored in the tree : {n: dict(gyro, freq [GHz], port, rl [m], zl [m])}."""
    out = {}
    for n in EC_SYS:
        b = f'.HEATING.ECH.EC{n}'
        out[n] = dict(gyro=m.value(f'{b}:GYRO_NAME'), freq=_float(m.value(f'{b}:FREQ')),
                      port=m.value(f'{b}:PORT'), rl=_float(m.value(f'{b}.LAUN:LAUNCH_R')),
                      zl=_float(m.value(f'{b}.LAUN:LAUNCH_Z')))
    return out


# ================================================================ signals of the viewers (kstar_bes_gui.py, kstar_ecei_gui.py)
ECE_RES = 1e-4    # [s] ECE of the viewer : averages over this time
MIRNOV = ('MC1T07', 'MC1T08') # default coils : toroidal array, 110.4 and 132.5 deg (kstardata/mc_pos.py); MC1T06 is dead in 2025
MIRNOV_ANGLE = {c: float(np.degrees(a)) for arr in mc_pos.get_mc_pos() for c, a in arr.items()} # MC1T01-20 toroidal, MC1P01-22 poloidal [deg]
MIRNOV_FS = 5e5   # [Hz] Mirnov data (2 MHz) are reduced to this rate, with an anti-aliasing filter


def time_scale(tree):
    """EFIT times are in ms, except the real-time EFIT (s) (geqdsk_dk_MDS.py)."""
    return 1.0 if tree.upper().startswith('EFITRT') else 1e-3


def block_average(t, y, res):
    n = int(round(res/np.median(np.diff(t)))) if res > 0 and len(t) > 1 else 1
    if n <= 1 or len(t) < n: return t, y
    m = len(t)//n
    return t[:m*n].reshape(m, n).mean(axis=1), y[:m*n].reshape(m, n).mean(axis=1)


def low_pass(t, y, fc):
    """Zero phase low pass at fc [Hz] of the levels y [channel, time]."""
    fs = 1/np.median(np.diff(t))
    return signal.sosfiltfilt(signal.butter(2, fc, fs=fs, output='sos'), y, axis=-1)


# ---------------------------------------------------------------- ECE of the viewers
def ece_data(shot, trange, Rrange):
    """time [s], R [cm], Te [keV] [channel, time], names of the ECE channels in Rrange [m], sorted by R.
    Offset : average over -0.5 to -0.1 s. Channels without a signal are left out."""
    names, R = parallel(shot, [ece_positions])[0]
    sel = [k for k in np.argsort(R) if np.isfinite(R[k]) and Rrange[0] <= R[k] <= Rrange[1]]
    if not sel: raise ValueError(f'no ECE channel in R {Rrange[0]:g}-{Rrange[1]:g} m')
    dt = (trange[1] - trange[0])/50000 if trange[1] - trange[0] > 1 else None # long : reduced by the server
    def read(m, c):
        t, y = m.in_range(c, trange, dt)
        if len(t) < 3: return None
        return *block_average(t, y, ECE_RES), np.mean(m.in_range(c, (-0.5, -0.1), 1e-3, uniform=True)[1])
    res = parallel(shot, [lambda m, c=names[k]: read(m, c) for k in sel])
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
        t, y = m.in_range(f'{c}:FOO', trange, uniform=True)
        y = signal.sosfiltfilt(signal.butter(4, [2e3, 2e5], 'bandpass', fs=1/(t[1] - t[0]), output='sos'), y)
        return 1.4826e3*float(np.median(np.abs(y)))
    res = parallel(shot, [lambda m, c=c: level(m, c) for c in MIRNOV_ANGLE])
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
            t, y = m.in_range(f'{c}:FOO', (a, b), uniform=True)
            q = max(1, int(round(1/(t[1] - t[0])/MIRNOV_FS)))
            if np.std(y) < 1e-4: raise ValueError(f'no signal of {c}')
            y = signal.resample_poly(y - np.mean(y), 1, q).astype(np.float32)
            return t[0] + np.arange(len(y))*q*(t[1] - t[0]), y
        c1, c2 = parallel(shot, [lambda m, c=c: coil(m, c) for c in coils])
        if not isinstance(c1, tuple): raise ValueError(f'no {coils[0]} data : {c1}')
        out = c1[0], c1[1], c2[1] if isinstance(c2, tuple) and len(c2[1]) == len(c1[1]) else None
    if len(out[0]) < 100: raise ValueError(f'no {coils[0]} data in {trange[0]:g}-{trange[1]:g} s')
    return *out, tuple(coils)


# ---------------------------------------------------------------- signals of the Timeline tab
# key : candidates (node, scale), sampling [s] ; the others are in TRACES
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
    tasks.update({k: lambda m, k=k, s=s: scalar(m, k, s) for k, s in TL_EFIT.items()})
    heat = {'nb1': [f'pnb_1{s}' for s in 'abc'], 'nb2': [f'pnb_2{s}' for s in 'abc'], 'ec': [f'pec{n}' for n in EC_SYS]}
    for k in sum(heat.values(), []):
        tasks[k] = lambda m, a=TRACES[k]: m.signal(a[0], a[1], a[3], a[2])
    tasks['pos'] = ece_positions
    out = {'te': [], 'range': (0.0, 10.0)}
    try:
        res = dict(zip(tasks, parallel(shot, list(tasks.values()))))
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
        sig = dict(zip(ch, parallel(shot, [lambda m, c=names[k]: m.ctx_signal(c, dt=2e-3) for k in ch]))) if ch else {}
        for ks in near:
            k = next((k for k in ks if isinstance(sig[k], tuple) and np.std(sig[k][1]) > 0), None)
            if k is None: continue
            t, y = sig[k]
            pre = (t > -0.5)*(t < -0.1)
            out['te'].append((f'{names[k]} (R = {R[k]:.2f} m)', t, (y - (np.mean(y[pre]) if pre.any() else 0))*1e-3))
    out['missing'] = [k for k in (*TL_NODES, *TL_EFIT, *heat, 'mirnov', 'te') if not out.get(k)]
    return out
