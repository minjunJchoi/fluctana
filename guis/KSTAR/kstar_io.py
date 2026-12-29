#!/usr/bin/env python
"""KSTAR data access (MDSplus) for the HCD planner (kstar_hcd_gui.py).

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

HERE = os.path.dirname(os.path.abspath(__file__))              # fluctana/dev/guis/KSTAR
FLUCTANA = os.environ.get('FLUCTANA_DIR', os.path.dirname(os.path.dirname(HERE)))
# geqdsk_dk3.py : in analysis (not in git), else the same file in examples (a new clone)
for _p in (FLUCTANA, os.path.join(FLUCTANA, 'analysis'), os.path.join(FLUCTANA, 'examples')):
    if os.path.isdir(_p) and _p not in sys.path:
        sys.path.append(_p)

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
    """(channel names, R [m]) of the ECE (2nd harmonic cold resonance, <ch>:RPOS2ND)."""
    names = ece_names(m.shot)
    try:
        R = np.asarray(m.get('[' + ','.join(f'\\{c}:RPOS2ND' for c in names) + ']'), float)
        R = R.reshape(len(names), -1)[:, 0]
    except Exception:
        R = np.full(len(names), np.nan)
        for i, c in enumerate(names):
            R[i] = _float(m.value(f'\\{c}:RPOS2ND'))
    return names, R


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
