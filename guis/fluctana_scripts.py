"""
Analysis scripts run by the buttons of fluctana_gui.py (ported from the OMFIT module "Fluctana")

  selectChannels         : ChannelSelector     (Add chs. / Remove chs.)
  checkRawData           : RawDataFigure       (Check)
  checkCrossSpectrogram  : load_cross_spectrogram, plot_cross_spectrogram
  correlation            : load_correlation, plot_correlation
  linSpecAnalysis        : load_linear, plot_linear
  nonlinSpecAnalysis     : load_bicoherence, plot_bicoherence
  statAnalysis           : load_stat, plot_stat

load_*(p) : read data and calculate. Run in a worker thread; never use pyplot or tkinter here
plot_*()  : make figures. Run in the main thread

p is a copy of the GUI settings (same structure as SettingsNamelist.txt of the OMFIT module)
"""

import glob
import inspect
import os
import re
import socket
import sys
import traceback

import h5py
import numpy as np

sys.path.insert(1, os.path.dirname(os.path.dirname(os.path.abspath(__file__)))) # fluctana folder

import matplotlib.pyplot as plt
from matplotlib._pylab_helpers import Gcf
from matplotlib.backend_bases import MouseEvent
from matplotlib.widgets import Button, RectangleSelector

import kstarbes
import kstareceirt
import westdata
import diiidbes
import diiidecei
import hl3data
from datapath import data_path
from fluctana import FluctAna, KstarEcei, KstarEceiRemote, KstarBes, DiiidBes

from omfitx import FigureNotebook, GuiError

DEVICES = ['KSTAR', 'DIII-D', 'HL-3', 'WEST']
TYPED = 'MDSplus' # diagnostics option of which channel names are typed by users

ECEI_SPLIT = 19392 # KSTAR ECEI names are L, H, G before this shot, and GT, GR, HT from this shot (see kstarecei.py)
ECEI_REMOTE = 35000 # KSTAR ECEI data are in the MDSplus server from this shot (see fluctana.py)

EFIT_TREE = 'EFIT01'
# local g-files {device : pattern}
GFILE = EFIT_TREE + '/EXP{0:06d}/g{0:06d}.*' # e.g. EFIT01/EXP023359/g023359.006900
EFIT_FILES = {'KSTAR': ['/home/users/mjchoi/data/KSTAR/' + GFILE, '/Users/mjchoi/Work/data/KSTAR/' + GFILE],
              'DIII-D': ['/Users/mjchoi/Work/data/DIIID/' + GFILE],
              'HL-3': [hl3data.HL3_PATH + '{0:06d}/equilibrium/g{0:06d}.*'],
              'WEST': []}
if os.environ.get('FLUCTANA_DATA'):
    EFIT_FILES['KSTAR'] = [data_path('KSTAR', None) + GFILE]
    EFIT_FILES['DIII-D'] = [data_path('DIIID', None) + GFILE]


#### ====================== Channels (OMFITlib_general) ======================
def set_diag_list(device, shot):
    """available diagnostics {description : value}"""
    if device == 'KSTAR':
        ecei = ['ECEI_GT', 'ECEI_GR', 'ECEI_HT'] if shot >= ECEI_SPLIT else ['ECEI_L', 'ECEI_H', 'ECEI_G']
        names = ecei + ['MIR', 'CSS', 'BES', 'MC1T', 'MC1P', TYPED]
    elif device == 'DIII-D':
        names = ['BES', 'LFS', TYPED] # LFS : ECEI. HFS is not read by FluctAna.add_data
    elif device == 'HL-3':
        names = ['ECEI', 'BES', TYPED]
    elif device == 'WEST':
        names = ['FECE', 'SECE', 'MC', TYPED]
    else:
        raise GuiError(f'Set proper diag lists for device {device}')
    return {name: name for name in names}


def expand_channels(clist):
    """
    Expand contracted names and remove overlaps
    ECEI_GT1301-1304 -> ECEI_GT1301, ..., ECEI_GT1304 (vertical and radial numbers), MC1T05-08 -> MC1T05, ..., MC1T08
    """
    expanded = []
    for cname in clist:
        m = re.match(r'^(.*?)(\d+)-(\d+)$', cname)
        if m is None:
            expanded.append(cname)
            continue
        prefix, first, last = m.groups()
        if len(first) != len(last):
            raise ValueError(f'{cname} : use the same number of digits, e.g. ECEI_GT1301-1304')
        if len(first) == 4:
            names = [f'{prefix}{v:02d}{f:02d}' for v in range(int(first[:2]), int(last[:2]) + 1) for f in range(int(first[2:]), int(last[2:]) + 1)]
        else:
            names = [f'{prefix}{n:0{len(first)}d}' for n in range(int(first), int(last) + 1)]
        if len(names) == 0:
            raise ValueError(f'{cname} : no channel in this range')
        expanded += names
    return list(dict.fromkeys(expanded))


def sort_channels(clist):
    return sorted(set(clist), key=lambda c: (re.search(r'\d*$', c).group(), c))


def grid_channels(names):
    # channels without R, z : positions on a grid of channel numbers
    num = [re.search(r'(\d*?)(\d{1,2})$', c).groups() for c in names]
    return names, np.array([float(n[1]) for n in num]), np.array([float(n[0][-2:] or 1) for n in num]), False


def read_h5_positions(fname, pattern):
    if not os.path.exists(fname):
        raise GuiError(f'No data file {fname}')
    with h5py.File(fname, 'r') as f:
        names = [c for c in f if re.match(pattern, c) and 'RPOS' in f[c].attrs]
        rpos = np.array([float(np.squeeze(f[c].attrs['RPOS'])) for c in names])
        zpos = np.array([float(np.squeeze(f[c].attrs['ZPOS'])) for c in names])
    if len(names) == 0:
        raise GuiError(f'No channel with its position in {fname}')
    return names, rpos, zpos, True


def available_channels(device, shot, diag):
    """
    names, rpos, zpos of all channels of the diagnostics, and
    whether they are (R, z) in [m] or a grid of channel numbers
    """
    if diag == TYPED:
        raise GuiError('Type the MDSplus node names (or channel names of FluctAna) in the channels entry.')

    if device == 'KSTAR':
        if diag.startswith('ECEI') and shot < ECEI_REMOTE:
            E = KstarEcei(shot, [f'{diag}0101-2408'])
            with h5py.File(E.fname, 'r') as f:
                idx = [c for c, cname in enumerate(E.clist) if cname in f['ECEI']]
            return [E.clist[c] for c in idx], E.rpos[idx], E.zpos[idx], True
        elif diag.startswith('ECEI'):
            fname = '{0:s}{1:06d}/ECEI.{1:06d}.{2:s}.h5'.format(kstareceirt.ECEI_PATH, shot, diag[5:])
            if os.path.exists(fname):
                return read_h5_positions(fname, diag + r'\d{4}$')
            check_server()
            E = KstarEceiRemote(shot, [f'{diag}0101-2408'])
            return E.clist, E.rpos, E.zpos, True
        elif diag == 'BES':
            check_server()
            E = KstarBes(shot, ['BES_0101-0416'], False)
            return E.clist, E.rpos, E.zpos, True
        elif diag == 'MIR':
            return grid_channels(expand_channels(['MIR_0101-1604']))
        elif diag == 'CSS':
            return grid_channels(expand_channels(['CSS_01-04']))
        elif diag == 'MC1T':
            return grid_channels(expand_channels(['MC1T01-20']))
        elif diag == 'MC1P':
            return grid_channels(expand_channels(['MC1P01-22']))
    elif device == 'DIII-D':
        if diag == 'BES':
            E = DiiidBes(shot, ['BES_01-64'])
            if np.all(E.rpos == 0):
                return grid_channels(E.clist)
            return E.clist, E.rpos, E.zpos, True
        names, rpos, zpos, _ = read_h5_positions('{0:s}{1:06d}/ECEI.{1:06d}.{2:s}.h5'.format(diiidecei.ECEI_PATH, shot, diag), diag + r'\d{4}$')
        return names, rpos, zpos, bool(np.max(rpos) < 3) # arbitrary positions (channel numbers) in some files
    elif device == 'HL-3':
        return read_h5_positions('{0:s}{1:06d}/HL3.{1:06d}.h5'.format(hl3data.HL3_PATH, shot), {'ECEI': r'ECEI_\d{4}$', 'BES': r'BES\d{2}$'}[diag])
    elif device == 'WEST':
        return read_h5_positions('{0:s}{1:06d}/WEST.{1:06d}.h5'.format(westdata.WEST_PATH, shot), diag + r'\d{2}$')

    raise GuiError(f'No channel selection for {diag} of {device}')


#### ====================== Data ======================
def check_server():
    """MDSplus connection to an unreachable server takes a long time : check it first"""
    server = kstarbes.MDSPLUS_SERVER
    if '://' in server: return
    host, _, port = server.partition(':')
    try:
        socket.create_connection((host, int(port or 8000)), timeout=3).close()
    except (OSError, ValueError):
        raise GuiError(f'Cannot connect to the MDSplus server {server}\nCheck the network (tunnel) or set MDSPLUS_SERVER before starting the GUI.')


def is_remote(device, shot, clist):
    if device != 'KSTAR' or 'MIR' in clist[0]:
        return False
    return 'ECEI' not in clist[0] or shot >= ECEI_REMOTE


def find_gaps(time):
    # index before each gap of the time base (e.g. triggered acquisition of WEST FECE, MC)
    dt = np.diff(time)
    return np.where(dt > 1.5*np.median(dt))[0]


def load_data(A, p, clist, trange, norm, strict=True, check_gaps=True):
    """
    Add one data set to A. strict : all channels are necessary (e.g. pairs of channels)
    return warnings
    """
    device, shot = p['EXPERIMENT']['device'], p['EXPERIMENT']['shot']
    clist = list(clist)
    notes = []

    if is_remote(device, shot, clist): check_server()

    try:
        A.add_data(dev=device, shot=shot, clist=list(clist), trange=trange, norm=norm)
    except Exception as e:
        traceback.print_exc()
        raise GuiError('Cannot load {:s} ... of {:s} #{:d} in [{:g}, {:g}] s\n{:s} : {}\n\nCheck the shot, channel names, and time window.'.format(
            clist[0], device, shot, trange[0], trange[1], type(e).__name__, e))

    D = A.Dlist[-1]
    if D.data is None or D.time is None or len(D.clist) == 0 or np.size(D.data) == 0 or len(D.time) < 2:
        raise GuiError(f'No data of {clist[0]} ... of {device} #{shot} in this time window')

    missing = [c for c in clist if c not in D.clist]
    if missing:
        if strict:
            raise GuiError('Failed to load ' + ', '.join(missing))
        notes.append('Failed to load ' + ', '.join(missing))
        for name in ['rpos', 'zpos', 'apos']: # positions are not removed with channels in kstarmds.py
            if len(getattr(D, name)) == len(clist):
                setattr(D, name, getattr(D, name)[[clist.index(c) for c in D.clist]])

    if norm == 3 and ((device == 'KSTAR' and 'ECEI' not in clist[0] and 'BES' not in clist[0]) or device == 'WEST'
                      or (device == 'DIII-D' and 'BES_' not in clist[0] and 'LFS' not in clist[0])):
        notes.append(f"'low-pass' normalization is not supported for {clist[0]} : data are not normalized")

    gaps = find_gaps(D.time)
    if len(gaps) > 0 and check_gaps:
        notes.append('Data of {:s} are not continuous : {:d} gap(s), the first one at [{:.4f}, {:.4f}] s. Results across a gap are not reliable'.format(
            clist[0], len(gaps), D.time[gaps[0]], D.time[gaps[0] + 1]))

    if not np.all(np.isfinite(D.data)):
        bad = [c for c, v in zip(D.clist, D.data) if not np.all(np.isfinite(v))]
        if len(bad) == len(D.clist):
            raise GuiError('No valid signal (NaN or inf after normalization) in ' + ', '.join(bad))
        notes.append('NaN or inf in ' + ', '.join(bad))

    # e.g. fill values of WEST SECE; raw data check (check_gaps = False) plots them as they are
    flat = [c for c, v in zip(D.clist, D.data) if np.all(v == v[0])]
    if flat and check_gaps:
        if len(flat) == len(D.clist):
            raise GuiError('No signal (constant value) in ' + ', '.join(flat))
        notes.append('No signal (constant value) in ' + ', '.join(flat) + ' : its plots are empty or meaningless')
    if check_gaps:
        for c, v in zip(D.clist, D.data):
            if c in flat or np.iscomplexobj(v): continue
            ratio = max(np.mean(v == np.max(v)), np.mean(v == np.min(v)))
            if ratio > 0.05:
                notes.append('Saturated signal in {:s} : {:.0f} % of the samples are at the same limit value'.format(c, ratio*100))

    return notes


def apply_filter(A, p, dnum):
    loc = p['ANALYSIS']['filterParameters']
    kind, sharp, cutoff = loc['FIR']['kind'], loc['FIR']['sharp'], loc['SVD']['cutoff']
    f1, f2 = np.array(loc['FIR']['frange'])*1000.0 # [kHz] -> [Hz]
    D = A.Dlist[dnum]

    if kind:
        if min(f1, f2) < 0 or max(f1, f2) >= D.fs/2:
            raise GuiError('Freq. lim. of the FIR filter should be within 0 and {:g} kHz'.format(D.fs/2000))
        if not 0 < sharp < 1:
            raise GuiError('Sharpness of the FIR filter should be between 0 and 1')
        if f1 == f2 == 0 or (f2 != 0 and f1 >= f2) or (kind == 'FIR_block' and f1 >= f2):
            raise GuiError('Check Freq. lim. of the FIR filter\n[0, f2] : low-pass, [f1, 0] : high-pass, [f1, f2] with f1 < f2 : band')

    if kind == 'FIR_pass':
        if f1 == 0:
            A.filt(dnum, kind, 0, f2, b=sharp)
        elif f2 == 0:
            A.filt(dnum, kind, f1, 0, b=sharp)
        else:
            A.filt(dnum, kind, f1, 0, b=sharp)
            A.filt(dnum, kind, 0, f2, b=sharp)
    elif kind == 'FIR_block':
        A.filt(dnum, kind, f1, f2, b=sharp)

    if cutoff != 1:
        if not 0 < cutoff < 1:
            raise GuiError('SVD cut off should be between 0 and 1')
        if len(D.clist) < 2:
            raise GuiError('SVD filter needs two or more channels')
        A.svd_filt(dnum, cutoff=cutoff)


def transform(A, p, full=None, fourier=False):
    """FFT or CWT with the basic parameters. full, fourier : overwrite the GUI options. return warnings"""
    basic = p['ANALYSIS']['basicParameters']
    cmode = 'Fourier' if fourier else basic['cmode']
    if not cmode:
        raise GuiError("Select 'Fourier basis' or 'Wavelet basis' for the calculation base")
    par = basic[cmode]
    if full is None: full = par['full']

    time = A.Dlist[0].time
    for D in A.Dlist[1:]:
        if len(D.time) != len(time) or abs(D.time[0] - time[0]) > 1/D.fs:
            raise GuiError('Time bases of the reference and target data are different')

    if cmode == 'wavelet' or fourier: # time axis of the result should be continuous
        for D in A.Dlist:
            gaps = find_gaps(D.time)
            if len(gaps) > 0:
                raise GuiError('Data are not continuous (gap at [{:.4f}, {:.4f}] s)\nSet the analysis time window without gaps'.format(
                    D.time[gaps[0]], D.time[gaps[0] + 1]))
    if cmode == 'wavelet' and any(np.iscomplexobj(D.data) for D in A.Dlist):
        raise GuiError('The wavelet basis supports real data only. Use the Fourier basis for complex data')

    if cmode == 'Fourier':
        if par['nfft'] < 4 or par['nfft'] > len(time):
            raise GuiError('NFFT should be between 4 and {:d} (number of samples in the time window)'.format(len(time)))
        if not 0 <= par['overlap'] < 1:
            raise GuiError('Overlap should be 0 <= overlap < 1')
        A.fftbins(nfft=par['nfft'], window=par['window'], overlap=par['overlap'], detrend=basic['detrend'], full=int(full))
    else:
        window = (time[-1] - time[0])*1e6
        if not 0 < par['tavg'] <= window*1.001:
            raise GuiError('Intg. win. should be between 0 and {:g} us (analysis time window)'.format(window))
        if not 0 < par['df']*1000 < A.Dlist[0].fs/4:
            raise GuiError('Check Freq. res. [kHz]')
        A.cwt(df=par['df']*1000, tavg=par['tavg'], detrend=basic['detrend'], full=int(full))

    # XX*XX = 0 in one segment is enough for NaN of values normalized in each segment (coherence, corr_coef)
    notes = []
    for D in A.Dlist:
        for c, cname in enumerate(D.clist):
            num = int(np.sum(~np.any(D.spdata[c], axis=1)))
            if num > 0:
                notes.append(f'{cname} has no fluctuation in {num} of {D.bins} segments : coherence and correlation coefficient cannot be calculated (empty plot)')
    return notes


def get_trange(p):
    t1, t2 = p['ANALYSIS']['basicParameters']['analysisTime']
    if t1 >= t2:
        raise GuiError('Check Analysis time window [s]')
    return [t1, t2]


def load_pairs(p, equal=False):
    """load and filter the reference (dnum = 0) and target (dnum = 1) data"""
    ref, tgt = p['DIAG']['ref_channels'], p['DIAG']['target_channels']
    if len(ref) == 0 or len(tgt) == 0:
        raise GuiError('Select the reference and target channels')
    if len(ref) != len(tgt) and (equal or len(ref) != 1):
        raise GuiError('Number of the reference channels ({:d}) should be {:s} that of the target channels ({:d})'.format(
            len(ref), 'the same with' if equal else '1 or the same with', len(tgt)))
    trange = get_trange(p)

    A = FluctAna()
    notes = []
    for dnum, (clist, apply) in enumerate([(ref, 'applyForRef'), (tgt, 'applyForTgt')]):
        notes += load_data(A, p, clist, trange, p['ANALYSIS']['basicParameters']['norm'])
        if p['ANALYSIS']['filterParameters'][apply]:
            apply_filter(A, p, dnum)
    A.list_data()
    return A, list(dict.fromkeys(notes))


def keep_val(A, dnum=1):
    # results of one calculation (the next calculation overwrites them)
    D = A.Dlist[dnum]
    return {k: getattr(D, k) for k in ['vkind', 'val', 'ax', 'rname', 'dist'] if hasattr(D, k)}


def use_val(A, result, dnum=1):
    for k, v in result.items():
        setattr(A.Dlist[dnum], k, v)


def check_snum(A, snum, dnum=1):
    if not 0 <= snum < len(A.Dlist[dnum].clist):
        raise GuiError('Sample channel number should be between 0 and {:d}'.format(len(A.Dlist[dnum].clist) - 1))


#### ====================== EFIT ======================
def read_gfile(fname):
    with open(fname, 'r') as f:
        nw, nh = [int(v) for v in f.readline().split()[-2:]]
        text = f.read()
    num = re.compile(r'[+-]?\d*\.\d+[Ee][+-]?\d+')
    data = np.array([float(v) for v in num.findall(text)])
    rdim, zdim, _, rleft, zmid = data[:5]
    psi = data[20 + 4*nw:20 + 4*nw + nw*nh].reshape(nh, nw)
    rest = data[20 + 5*nw + nw*nh:]
    # numbers of boundary and limiter points
    m = re.search(r'^\s*(\d+)\s+(\d+)\s*$', text, re.MULTILINE)
    nb, nl = int(m.group(1)), int(m.group(2))
    return {'r': np.linspace(rleft, rleft + rdim, nw), 'z': np.linspace(zmid - zdim/2, zmid + zdim/2, nh), 'psi': psi,
            'bdry': rest[:2*nb].reshape(nb, 2), 'lim': rest[2*nb:2*nb + 2*nl].reshape(nl, 2)}


def read_efit(device, shot, time):
    """equilibrium at the time slice closest to time [ms], or None if not available"""
    try:
        files = [f for pattern in EFIT_FILES[device] for f in glob.glob(pattern.format(shot)) if re.search(r'\.\d+$', f)]
        if files:
            fname = min(files, key=lambda f: abs(int(f.split('.')[-1]) - time))
            eq = read_gfile(fname)
            eq['time'] = int(fname.split('.')[-1])
            print(f'EFIT from {fname}')
            return eq

        if device == 'WEST':
            w = westdata.get_eq(shot)
            if w is None: return None
            i = int(np.nanargmin(np.abs(w['TIME']*1000 - time)))
            return {'r': w['R'], 'z': w['Z'], 'psi': w['PSI'][i], 'psi_bdry': float(w['PSI_BND'][i]),
                    'lim': np.column_stack([w['WALL_R'], w['WALL_Z']]), 'time': float(w['TIME'][i]*1000)}

        if device == 'KSTAR':
            from MDSplus import Connection
            check_server()
            conn = Connection(kstarbes.MDSPLUS_SERVER)
            conn.openTree(EFIT_TREE, shot)
            node = f'\\{EFIT_TREE}::TOP.RESULTS.GEQDSK.'
            times = conn.get(f'dim_of({node}PSIRZ, 2)').data()
            i = int(np.argmin(np.abs(times - time)))
            eq = {'r': conn.get(f'dim_of({node}PSIRZ, 0)').data(), 'z': conn.get(f'dim_of({node}PSIRZ, 1)').data(),
                  'psi': conn.get(f'data({node}PSIRZ)[*,*,{i}]').data(), 'time': float(times[i]),
                  'bdry': np.column_stack([conn.get(f'data({node}{b})[*,{i}]').data() for b in ['RBBBS', 'ZBBBS']]),
                  'lim': conn.get(f'data({node}LIM)').data()}
            eq['psi'] = np.reshape(eq['psi'], (len(eq['z']), len(eq['r'])))
            conn.closeTree(EFIT_TREE, shot)
            conn.disconnect()
            print(f'EFIT from the MDSplus server ({EFIT_TREE})')
            return eq
    except GuiError as e:
        print(e)
    except Exception:
        traceback.print_exc()
    return None


def plot_efit(ax, eq):
    ax.contour(eq['r'], eq['z'], eq['psi'], 20)
    label = 'EFIT bdry {:g} ms'.format(eq['time'])
    if 'bdry' in eq:
        bdry = eq['bdry'][eq['bdry'][:, 0] > 0] # unused points are 0
        ax.plot(bdry[:, 0], bdry[:, 1], lw=3, color='b', label=label)
    else:
        ax.contour(eq['r'], eq['z'], eq['psi'], [eq['psi_bdry']], linewidths=3, colors='b')
        ax.plot([], [], lw=3, color='b', label=label)
    ax.plot(eq['lim'][:, 0], eq['lim'][:, 1], color='k', lw=5)


#### ====================== selectChannels ======================
def load_channels(p, diag):
    device, shot = p['EXPERIMENT']['device'], p['EXPERIMENT']['shot']
    try:
        names, rpos, zpos, is_rz = available_channels(device, shot, diag)
    except GuiError:
        raise
    except Exception as e:
        traceback.print_exc()
        raise GuiError(f'Cannot get channels of {diag} for {device} #{shot}\n{type(e).__name__} : {e}')
    eq = read_efit(device, shot, np.mean(p['ANALYSIS']['basicParameters']['analysisTime'])*1000) if is_rz else None
    return names, np.asarray(rpos), np.asarray(zpos), is_rz, eq


class ChannelSelector:
    """
    Interactive channel selection
    desc      : 'ref', 'target' or 'sample'
    operation : 'add' or 'remove'
    get_channels(desc)        : channels selected now
    set_channels(desc, clist) : update the GUI. returns False if the diagnostics (or shot) in the GUI is not that of this figure
    """
    MARKER = {'ref': '+r', 'target': 'xr', 'sample': 'xr'}

    def __init__(self, p, channels, diag, desc, operation, get_channels, set_channels):
        names, self.rpos, self.zpos, is_rz, eq = channels
        self.names = np.array(names)
        self.desc, self.operation = desc, operation
        self.get_channels, self.set_channels = get_channels, set_channels
        device, shot = p['EXPERIMENT']['device'], p['EXPERIMENT']['shot']

        self.fig, ax = plt.subplots(figsize=(14, 8))
        self.fig.canvas.manager.set_window_title(f'{device} #{shot} {diag} : {operation} {desc} channels')
        ax.plot(self.rpos, self.zpos, 's', mfc='w', mec='k', mew=0.8, label='Available channels', markersize=10, zorder=3)

        self.lines = {}
        for d in {'ref': ['ref', 'target'], 'target': ['target', 'ref'], 'sample': ['sample']}[desc]:
            self.lines[d], = ax.plot([], [], self.MARKER[d], label=d.upper(), markersize=10, mew=1.5, zorder=4)
        self.refresh()

        for c in [0, -1]: # annotate the first and last channels
            cname = names[c]
            ax.annotate(cname[5:] if cname.startswith(('ECEI_', 'MIR_')) else cname, (self.rpos[c], self.zpos[c]), xytext=(6, 6), textcoords='offset points', zorder=5)

        title = f"Press 'z' : zoom <=> select mode\nDrag & release to {operation} {desc} channels in select mode"
        if 'ECEI' in diag and is_rz:
            title += '\n Channel positions need corrections using syndia'
        if is_rz and eq is None:
            title += '\n (EFIT is not available)'
        ax.set_title(title)

        if is_rz:
            ax.set_xlabel('R [m]')
            ax.set_ylabel('z [m]')
            if eq is not None: plot_efit(ax, eq)
            ax.set_aspect('equal')
            if device == 'KSTAR':
                ax.set_xlim(1.3, None if eq is not None else 2.4)
                ax.set_ylim(-0.35, 0.35)
            else:
                margin = 0.1 + 0.2*max(np.ptp(self.rpos), np.ptp(self.zpos))
                ax.set_xlim(np.min(self.rpos) - margin, np.max(self.rpos) + margin)
                ax.set_ylim(np.min(self.zpos) - margin, np.max(self.zpos) + margin)
        else:
            ax.set_xlabel('Channel number')
            ax.set_ylabel('Row number')
            ax.margins(0.1)
        ax.legend(loc='upper right')

        # 'props' was 'rectprops' before matplotlib 3.5
        props = 'props' if 'props' in inspect.signature(RectangleSelector.__init__).parameters else 'rectprops'
        self.selector = RectangleSelector(ax, self.select, useblit=False, button=[1], minspanx=5, minspany=5, spancoords='pixels',
                                          interactive=False, **{props: dict(edgecolor='black', alpha=1, fill=False)})
        self.fig.canvas.mpl_connect('key_press_event', self.on_key)
        self.fig._fluctana = self # keep the reference while the figure is open
        plt.show()

    def refresh(self):
        for d, line in self.lines.items():
            mask = np.isin(self.names, self.get_channels(d))
            line.set_data(self.rpos[mask], self.zpos[mask])
        self.fig.canvas.draw_idle()

    def on_key(self, event):
        if event.key in ['z', 'Z'] and self.fig.canvas.toolbar is not None:
            self.fig.canvas.toolbar.zoom()

    def select(self, eclick, erelease):
        (x1, x2), (y1, y2) = sorted([eclick.xdata, erelease.xdata]), sorted([eclick.ydata, erelease.ydata])
        mask = (self.rpos > x1)*(self.rpos < x2)*(self.zpos > y1)*(self.zpos < y2)
        selected = [str(c) for c in self.names[mask]]
        if len(selected) == 0: return
        print(self.operation, selected)

        clist = self.get_channels(self.desc)
        if self.operation == 'add':
            clist = sort_channels(clist + selected)
        else:
            clist = [c for c in clist if c not in selected]
        self.set_channels(self.desc, clist)
        self.refresh()


#### ====================== checkRawData ======================
MAX_CHECK = 4 # maximum number of channels

def load_raw(p):
    clist = p['ANALYSIS']['checkParameters']['sample_channels'][:MAX_CHECK]
    if len(clist) == 0:
        raise GuiError('Select the sample channels')
    A = FluctAna()
    notes = load_data(A, p, clist, [-100, 300], 0, strict=False, check_gaps=False) # full time range, not normalized
    A.list_data()

    D = A.Dlist[0]
    raw = {'time': D.time, 'data': D.data, 'fs': D.fs}
    if len(D.time) > 100000: # down sampling only for plot
        A.downsample(0, q=10, verbose=0)
    return A, raw, notes


class RawDataFigure:
    """raw signals and spectrograms of the sample channels. Zoomed time range = Analysis time window"""
    MAX_BINS = 3000 # number of time bins of a spectrogram image

    def __init__(self, A, raw, nfft, set_time, reset):
        # nfft() : returns NFFT of the GUI, set_time([t1, t2]) : updates the GUI, reset(fig) : closes fig and runs this check again
        D = A.Dlist[0]
        self.D, self.raw, self.nfft, self.set_time = D, raw, nfft, set_time
        self.num = num = len(D.clist)
        self.spec_axes = []
        self.drawing = False

        self.fig = plt.figure(figsize=(max(5*num, 7), 9))
        self.axes = []
        for c, cname in enumerate(D.clist):
            ax = self.fig.add_subplot(2, num, c + 1, sharex=self.axes[0] if c > 0 else None)
            ax.plot(D.time, D.data[c, :].real)
            ax.set_xlim(D.time[0], D.time[-1])
            ax.set_title('#{:d}, {:s} ({:.1f}, {:.1f})'.format(D.shot, cname, D.rpos[c]*100, D.zpos[c]*100), fontsize=10) # [cm]
            ax.set_xlabel('Time [s]')
            if c == 0: ax.set_ylabel('Signal')
            self.axes.append(ax)
        self.fig.subplots_adjust(left=0.12/num + 0.03, right=0.97, bottom=0.17, top=0.95, hspace=0.25, wspace=0.25)

        self.bspec = Button(self.fig.add_axes([0.35 + num*0.09, 0.01, 0.40 - num*0.08, 0.04]), 'Plot spectrogram')
        self.bspec.on_clicked(self.plot_spectrogram)
        self.breset = Button(self.fig.add_axes([0.80, 0.01, 0.17 - num*0.03, 0.04]), 'Reset', hovercolor='0.4')
        self.breset.on_clicked(lambda event: reset(self.fig))

        self.axes[0].callbacks.connect('xlim_changed', self.on_xlim)
        self.fig._fluctana = self # keep the reference while the figure is open
        plt.show()

    def on_xlim(self, ax):
        if self.drawing: return # not zoomed by users
        t1, t2 = sorted(ax.get_xlim())
        window = [round(float(t), 3 if t2 - t1 > 0.02 else 5) for t in (t1, t2)] # [s]
        if window[0] < window[1]: self.set_time(window)

    def plot_spectrogram(self, event=None):
        # spectrograms of the time range shown now, under the raw signals
        try:
            nfft = self.nfft()
        except GuiError as e:
            print(e)
            return
        time, fs = self.raw['time'], self.raw['fs']
        xlim = self.axes[0].get_xlim()
        idx = np.where((time >= xlim[0])*(time <= xlim[1]))[0]
        if nfft < 4 or len(idx) < nfft:
            print(f'Too few samples ({len(idx)}) for the spectrogram with NFFT = {nfft}')
            return
        # 90 % overlap, or less if the image has too many time bins
        step = max(int(np.ceil(nfft*0.1)), len(idx)//self.MAX_BINS)

        self.drawing = True
        try:
            self.draw_spectrogram(time, fs, idx, nfft, step, xlim)
        finally:
            self.drawing = False
        self.fig.canvas.draw_idle()

    def draw_spectrogram(self, time, fs, idx, nfft, step, xlim):
        for ax in self.spec_axes: ax.remove()
        self.spec_axes = []
        self.fig.canvas.manager.set_window_title(f'NFFT : {nfft}')
        self.fig.subplots_adjust(hspace=0.0)

        for c, ax0 in enumerate(self.axes):
            ax0.tick_params(labelbottom=False)
            ax0.set_xlabel('')
            ax = self.fig.add_subplot(2, self.num, self.num + c + 1, sharex=ax0, sharey=self.spec_axes[0] if c > 0 else None)
            self.spec_axes.append(ax)
            ax.set_xlabel('Time [s]')
            if c == 0: ax.set_ylabel('Frequency [kHz]')

            x = self.raw['data'][c, idx[0]:idx[-1] + 1]
            mean = np.mean(x)
            if mean != 0: x = x/mean - 1
            # one image for each block without gaps
            images = []
            t = time[idx[0]:idx[-1] + 1]
            edges = np.concatenate([[0], find_gaps(t) + 1, [len(t)]])
            for i1, i2 in zip(edges[:-1], edges[1:]):
                if i2 - i1 < nfft: continue
                tbins, freq, power = spectrogram(x[i1:i2], nfft, step, fs)
                images.append((t[i1] + tbins, freq, 10*np.log10(np.maximum(power, np.finfo(float).tiny))))
            valid = np.concatenate([p[p > -3000] for _, _, p in images]) if images else np.array([]) # without zero signal
            if len(valid) == 0 or not np.all(np.isfinite(valid)):
                print('Fail to get spectrum of channel {}'.format(self.D.clist[c]))
                continue
            pmin, pmax = np.min(valid), np.max(valid)
            half = step/fs/2
            for tbins, freq, power in images:
                ax.imshow(power, origin='lower', aspect='auto', interpolation='nearest', cmap='RdYlBu_r',
                          extent=(tbins[0] - half, tbins[-1] + half, freq[0]/1000, freq[-1]/1000), vmin=pmin + 0.55*(pmax - pmin), vmax=pmax)
            ax.set_ylim(freq[0]/1000, freq[-1]/1000)
        self.axes[0].set_xlim(xlim) # changed by imshow


def spectrogram(x, nfft, step, fs):
    # time bins (center) [s], frequency [Hz], power [frequency, time]
    start = np.arange(0, len(x) - nfft + 1, step)
    window = np.hanning(nfft)
    full = np.iscomplexobj(x) # -fN ~ fN for complex data
    freq = np.fft.fftshift(np.fft.fftfreq(nfft, 1/fs)) if full else np.arange(nfft//2 + 1)*fs/nfft
    power = np.zeros((len(freq), len(start)))
    for i in range(0, len(start), 500): # save memory
        seg = x[start[i:i + 500, None] + np.arange(nfft)]
        spec = np.fft.fftshift(np.fft.fft(seg*window, axis=1), axes=1) if full else np.fft.rfft(seg*window, axis=1)
        power[:, i:i + 500] = (np.abs(spec)**2).T
    return (start + nfft/2)/fs, freq, power/(fs*np.sum(window**2))


#### ====================== checkCrossSpectrogram ======================
def load_cross_spectrogram(p):
    par = p['ANALYSIS']['checkParameters']
    ch1, ch2 = par['sample_ch1'], par['sample_ch2']
    if len(ch1) == 0 or len(ch1) != len(ch2):
        raise GuiError('Set the same number of channels for the cross power spectrogram')
    A = FluctAna()
    notes = []
    for clist in [ch1, ch2]:
        notes += load_data(A, p, clist, get_trange(p), 1)
    A.list_data()
    notes += transform(A, p, fourier=True)
    return A, notes


def plot_cross_spectrogram(A):
    A.xspec(done=0, dtwo=1, thres=0.1)


#### ====================== correlation ======================
def notebook_size(cnum):
    col = min(cnum, 8)
    return 400 + 200*col, 100 + int(np.ceil(cnum/col))*300


def plot_notebook(root, outputs, name, title, A, results):
    """
    One tab for each result {tab : (result, mplot options)}
    Results are overplotted if the window is open, for comparison of different channels or parameters
    """
    cnum = len(A.Dlist[1].clist)
    out = outputs.get(name)
    overplot = out is not None and out['notebook'].is_open() and out['cnum'] == cnum
    if not overplot:
        out = outputs[name] = {'notebook': FigureNotebook(root, title, notebook_size(cnum)), 'cnum': cnum, 'axs': {}}

    for tab, (result, options) in results.items():
        use_val(A, result)
        fig = out['axs'][tab][0].figure if overplot else out['notebook'].add_figure(tab)
        _, out['axs'][tab] = A.mplot(dnum=1, type='val', fig=fig, axs=out['axs'].get(tab), show=0, **options)
        if overplot:
            for ax in out['axs'][tab]: ax.legend(fontsize='x-small')
    out['notebook'].draw()
    out['notebook'].lift()


def load_correlation(p, pkind):
    if pkind == 'image' and len(p['DIAG']['target_channels']) < 4:
        raise GuiError('Select 4 or more target channels for the image')
    A, notes = load_pairs(p)
    notes += transform(A, p, full=1) # full spectrum is necessary
    results = {}
    if pkind == 'raw':
        A.correlation(done=0, dtwo=1)
        results['Cross correlation'] = (keep_val(A), {})
    A.corr_coef(done=0, dtwo=1)
    results['Cross corr. coef.'] = (keep_val(A), {})
    return A, results, notes


def plot_correlation(root, outputs, p, pkind, A, results):
    if pkind == 'raw':
        plot_notebook(root, outputs, 'correlation', 'Correlation Analyses', A, results)
        return

    snum = p['ANALYSIS']['correlationPara']['snum']
    check_snum(A, snum)
    D = A.Dlist[1]
    if np.linalg.matrix_rank(np.column_stack([D.rpos - np.mean(D.rpos), D.zpos - np.mean(D.zpos)]), tol=1e-3) < 2:
        raise GuiError('Target channels should be distributed in both R and z for the image')
    A.iplot(dnum=1, snum=snum, type='val', vlimits=[-0.1, 0.1], istep=0.002, imethod='cubic', bcut=0.03, pmethod='contour')

    # iplot is empty until the first click : show the image at zero time lag by a click event
    fig = plt.gcf()
    ax = fig.axes[0]
    ax.set_xlim(D.ax[0]*1e6, D.ax[-1]*1e6)
    val = D.val[snum, :].real
    vmax = np.nanmax(np.abs(val))*1.1
    if np.isfinite(vmax) and vmax > 0: ax.set_ylim(-vmax, vmax)
    x, y = ax.transData.transform((0, 0))
    fig.canvas.callbacks.process('button_press_event', MouseEvent('button_press_event', fig.canvas, x, y, button=1))


#### ====================== linSpecAnalysis ======================
def load_linear(p, pkind):
    A, notes = load_pairs(p, equal=(pkind == 'SKw'))
    if pkind == 'SKw':
        R, T = A.Dlist
        if np.min(np.hypot(T.rpos - R.rpos, T.zpos - R.zpos)) < 1e-6:
            raise GuiError('Reference and target channels of each pair should have different positions')
        if p['ANALYSIS']['linearSpecPara']['kstep'] <= 0:
            raise GuiError('K step should be larger than 0')
    notes += transform(A, p)
    results = {}
    if pkind != 'SKw':
        names = ['Cross power', 'Coherence', 'Cross phase'] if pkind == 'raw' else ['Cross RMS', 'Summed coherence', 'Phase velocity']
        for name, func, options in zip(names, [A.cross_power, A.coherence, A.cross_phase], [{}, {'ylimits': [0, 1]}, {}]):
            func(done=0, dtwo=1)
            results[name] = (keep_val(A), options)
    return A, results, notes


def plot_linear(root, outputs, p, pkind, A, results):
    par = p['ANALYSIS']['linearSpecPara']
    if pkind == 'raw':
        plot_notebook(root, outputs, 'linear', 'Linear Spectral Analyses', A, results)
    elif pkind == 'image':
        check_snum(A, par['snum'])
        freq = A.Dlist[1].ax/1000
        if np.sum((freq >= par['frange'][0])*(freq <= par['frange'][1])) < 2:
            raise GuiError('Freq. range [kHz] should include two or more frequency bins')
        row = int(np.ceil(len(A.Dlist[1].clist)/8))
        notebook = FigureNotebook(root, 'Linear Spectral Analyses', (500, 680 + int(600/23)*row))
        for tab, (result, _) in results.items():
            use_val(A, result)
            A.cplot(dnum=1, snum=par['snum'], frange=par['frange'], fig=notebook.add_figure(tab)) # drawn only with show = 1
        notebook.draw()
    elif pkind == 'SKw':
        A.skw(done=0, dtwo=1, kstep=par['kstep'])


#### ====================== nonlinSpecAnalysis ======================
def load_bicoherence(p):
    A, notes = load_pairs(p)
    notes += transform(A, p, full=1) # full spectrum is necessary
    return A, notes


def plot_bicoherence(A):
    A.bicoherence(done=0, dtwo=1)


#### ====================== statAnalysis ======================
def load_stat(p, pkind):
    """target channels are used"""
    clist = p['DIAG']['target_channels']
    if len(clist) == 0:
        raise GuiError('Select the target channels (statistical analyses use the target channels)')
    basic, par = p['ANALYSIS']['basicParameters'], p['ANALYSIS']['statPara'].get(pkind, {})

    A = FluctAna()
    notes = load_data(A, p, clist, get_trange(p), basic['norm'], strict=False)
    if p['ANALYSIS']['filterParameters']['applyForTgt']:
        apply_filter(A, p, 0)
    A.list_data()

    tnum = len(A.Dlist[0].time)
    if 'bins' in par and not 1 <= par['bins'] <= tnum//10:
        raise GuiError(f'Bins should be between 1 and {tnum//10}')
    if 'fitrange' in par and not 0 < par['fitrange'][0] < par['fitrange'][1]:
        raise GuiError('Check Fitting range [us]')

    if pkind == 'hurst':
        A.hurst(dnum=0, bins=par['bins'], detrend=basic['detrend'], fitrange=par['fitrange'])
    elif pkind == 'ch':
        if par['q'] < 1 or not 2 <= par['d'] <= 8:
            raise GuiError('Downsample q should be 1 or larger, and Dimension should be between 2 and 8')
        if par['q'] > 1:
            A.downsample(0, q=par['q'], verbose=0)
    elif pkind == 'intmit':
        if not 0 < par['qstep'] <= 1 or not 0 <= par['overlap'] < 1:
            raise GuiError('Check q step (0 < q step <= 1) and Overlap (0 <= overlap < 1)')
    return A, notes


def plot_stat(outputs, p, pkind, A):
    basic, par = p['ANALYSIS']['basicParameters'], p['ANALYSIS']['statPara'].get(pkind, {})
    if pkind == 'sk':
        A.skplane(dnum=0, detrend=basic['detrend'], verbose=1)
    elif pkind == 'hurst':
        # overplotted if the figure is open
        cnum = len(A.Dlist[0].clist)
        out = outputs.get('hurst')
        overplot = out is not None and any(m.canvas.figure is out['fig'] for m in Gcf.get_all_fig_managers()) and out['cnum'] == cnum
        fig, axs = (out['fig'], out['axs']) if overplot else (None, None)
        fig, axs = A.mplot(dnum=0, type='val', fig=fig, axs=axs, show=int(overplot))
        outputs['hurst'] = {'fig': fig, 'axs': axs, 'cnum': cnum}
        fig.canvas.draw_idle()
        plt.show()
    elif pkind == 'ch':
        A.chplane(dnum=0, d=par['d'], bins=par['bins'], verbose=1)
    elif pkind == 'intmit':
        A.intermittency(dnum=0, bins=par['bins'], overlap=par['overlap'], qstep=par['qstep'], fitrange=par['fitrange'], verbose=1)
