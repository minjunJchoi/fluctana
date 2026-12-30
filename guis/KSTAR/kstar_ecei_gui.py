"""
KSTAR ECEI image viewer with ECE time traces (Tk GUI) ; made from kstar_bes_gui.py

    python kstar_ecei_gui.py -shot 13728 -trange 2.4 2.45 -layout combined      (default shot and time)
    python kstar_ecei_gui.py -shot 23359 -trange 6.8 7.0      (OMFIT-Fluctana tutorial)
    python kstar_ecei_gui.py -shot 37389 -trange 4.5 4.55 -frange 5 50 -mode corr -ref 1204
    python kstar_ecei_gui.py -shot 28330 -trange 4.5 4.55 -dev GR HT

(conda base environment, ssh tunnel to the KSTAR MDSplus server open : $MDSPLUS_SERVER)
ECEI has three devices of 24 (vertical) x 8 (radial) channels : GT, GR, HT (L, H, G before shot 19392). All of them are
shown together. Each device has its own channel selection (reference and comparison channel, radial array, channels in use);
all options of the analysis (filter, quantity, image, spectrograms ...) are shared.
Data are read by kstar_ecei.py : the hdf5 files of kstarecei.py and kstareceirt.py, else MDSplus (shot > 35000);
ECE, Mirnov coils, EFIT and the plasma parameters by kstar_io.py from MDSplus. It needs kstar_ecei.py and kstar_io.py
next to this file, and fluctana/dev two folders above (another path : $FLUCTANA_DIR).
Figures (save button of the toolbar) go to the folder figs next to this file (~/fluctana_figs if it cannot be written).
Channel ECEI_<dev>vvff : row vv (01-24, vertical), column ff (01-08, radial; 01 : largest R).
Only the ECEI time range is read (a whole shot is about 5 GB per device) : another time range takes some seconds.

Window
  bottom: status bar (errors red, warnings orange); below the plots : selected time [s], step [us], play
  left  : parameters, in groups; [?] of each group opens its help
          Data   : shot, time ranges, ECE R range, devices to read -> [Load] ; [Channels...] : channels in use
          Filter, Spectrograms, Te profile, Quantity, Image, Traces : options shared by the devices
          Device : the active device, and its reference channel, comparison channel and radial array.
                   The traces, the ECEI spectrogram and the spectra are of the active device
          A field is applied with Enter (or by leaving it, e.g. a click anywhere else); Data fields with [Load].
          Escape puts the value in use back.
          Field colours : white = in use, yellow = changed, not applied yet, red = cannot be read, gray = not used.
  right : Timeline tab (shown first) : main plasma parameters of the whole shot, Mirnov and ECEI spectrograms, ECE Te.
                        Drag : ECEI and ECE time range -> Viewer tab ; click : select the time
          Viewer tab
            left  : four panels with the same time axis (click or drag : select the time)
                    spectrogram of the Mirnov coils, spectrogram of the active device (raw data; dashed : filter band),
                    ECE traces, traces of one radial array of the active device (same quantity as the image)
            right : images of the three devices on the (R, z) channel positions, with the same scale,
                    from the smallest R (left) to the largest.
                    Click : that device is the active one, and the channel its reference.
                    Layout combined : one image of all devices, with one reference channel.
                    Below : ECE Te profile at the selected time; shaded : R range of each device
          Log tab : messages of the data readers

Keys (outside the entry fields) : [left/right or a/d] prev/next step, [up/down or w/x] step x2 / /2,
                                  [space] play/pause; [Escape] in a field : leave it
"""

import sys, os
import argparse
import copy
import contextlib
import io
import queue
import threading
import traceback
import numpy as np
from concurrent.futures import ThreadPoolExecutor

HERE = os.path.dirname(os.path.abspath(__file__)) # fluctana/dev/guis/KSTAR
FIG_DIR = os.path.join(HERE, 'figs') if os.access(HERE, os.W_OK) else os.path.expanduser('~/fluctana_figs') # saved figures (in the home folder for users of a shared installation)

parser = argparse.ArgumentParser(description="KSTAR ECEI image viewer (3 devices) with ECE")
parser.add_argument("-shot", type=int, default=13728, help="shot number (default: a rotating mode of 10.6 kHz, seen by the three devices)")
parser.add_argument("-trange", nargs=2, type=float, default=[2.4, 2.45], help="ECEI time range [s]")
parser.add_argument("-etrange", nargs=2, type=float, default=None, help="ECE time range [s] (default: trange)")
parser.add_argument("-Rrange", nargs=2, type=float, default=[1.5, 2.25], help="R range of ECE channels [m]")
parser.add_argument("-dev", nargs='+', type=str.upper, default=None, help="ECEI devices to read (default: all; GT GR HT, before shot 19392 L H G); the first one is active at the start")
parser.add_argument("-norm", type=int, default=3, choices=[1, 3], help="ECEI normalization (3: dI/I by the slow signal, below -fbase; 1: by trange average)")
parser.add_argument("-fbase", type=float, default=10, help="low pass of the slow signal for -norm 3 [Hz] (as kstareceirt.py)")
parser.add_argument("-frange", nargs=2, type=float, default=[1, 20], help="ECEI band pass filter [kHz] (fL fH, 0 : no filter on that side)")
parser.add_argument("-mode", type=str, default='dI/I', choices=['dI/I', 'std', 'env', 'corr', 'length'], help="quantity of the ECEI images and traces (std : dI/I divided by its standard deviation, env : fluctuation intensity, length : radial correlation length of the envelope)")
parser.add_argument("-interp", type=str, default='cubic', choices=['none', 'linear', 'cubic'], help="image interpolation")
parser.add_argument("-layout", type=str, default='separate', choices=['separate', 'combined'], help="ECEI images : one for each device, or one image of all devices with a common reference channel")
parser.add_argument("-ref", type=int, default=1702, help="reference channel number of each device at the start (1702 : row 17, column 2)")
parser.add_argument("-row", type=int, default=None, help="radial array (row 1-24; 0 = vertical average) in the trace panel at the start (default: row of -ref)")
parser.add_argument("-dead", type=float, default=0.01, help="signal level [V] below which an ECEI channel is dead (as kstareceirt.py)")
parser.add_argument("-prof", type=str, default='abs', choices=['abs', 'rel'], help="ECE Te profile (abs: Te, rel: (Te - <Te>)/<Te>)")
parser.add_argument("-mirnov", nargs=2, type=str, default=['MC1T07', 'MC1T08'], help="Mirnov coils (MC1T01-20, MC1P01-22) : first one, second one of the cross power")
parser.add_argument("-efit", type=str, default='EFIT04', help="EFIT tree of the Timeline tab (13728 has no EFIT01; 18945 and 19118 have no EFIT04)")
args = parser.parse_args()

import kstar_io as kio # ECE, Mirnov coils and the signals of the Timeline
import kstar_ecei as ke
from kstar_ecei import NROW, NCOL

def valid_channel(n):
    """n : channel number vvff"""
    return 1 <= n//100 <= NROW and 1 <= n % 100 <= NCOL

if args.dev is not None and not set(args.dev) <= set(ke.devices(args.shot)):
    parser.error(f'-dev : the devices of {args.shot} are {" ".join(ke.devices(args.shot))}')
if not valid_channel(args.ref): parser.error('-ref : row 01-24 and column 01-08, e.g. 1204')
if args.row is not None and not 0 <= args.row <= NROW: parser.error('-row : 0-24')

import tkinter as tk
import tkinter.font
from tkinter import ttk
import matplotlib
matplotlib.use('TkAgg')
import matplotlib.ticker
import matplotlib.patches
import matplotlib.patheffects
from matplotlib.figure import Figure
from matplotlib.backends.backend_tkagg import FigureCanvasTkAgg, NavigationToolbar2Tk
from scipy import ndimage, signal
from scipy.linalg import solveh_banded
from scipy.interpolate import RegularGridInterpolator

BASE_PAD = 0.1 # [s] padding for the slow signal (-norm 3)
TPAD = 5e-3  # [s] padding of ECEI data to exclude the filter edge effects
MIRNOV_PAD = 0.1 # [s] padding of the Mirnov data, enough for a frequency step of 7.5 Hz
UPSAMPLE = 5 # interpolation points between channels
TRACE_NPIX = 1500  # ECEI traces : max. number of min/max bins drawn in the visible time range
DEV_COLORS = ['tab:blue', 'tab:orange', 'tab:green'] # R range of each device in the ECE panels
ROW_COLORS = ['#000000', '#1f4e9c', '#2e7d32', '#7b3f99', '#00838f', '#8d6e00', '#ad1457', '#5d4037'] # ECEI traces : colour of each row (vertical position)
AVG_COLOR = '#b35900' # ECEI traces : vertical average (row 0)


#### ====================== Data ======================
def normalized(Te):
    """(Te/<Te> - 1)/std of each channel"""
    with np.errstate(invalid='ignore', divide='ignore'): # a constant signal : no trace
        data = Te/np.mean(Te, axis=1, keepdims=True) - 1.0
        return data/np.std(data, axis=1, keepdims=True)


# panels : (height, left axis, right axis), axis : (label, ylim, [(key, label, colour, line style)]); signals : kstar_io.timeline_data
TL_PANELS = [
    (1.0, ('Ip [MA]', (0, None), [('ip', 'Ip', 'k', '-'), ('ip_ref', 'target', 'k', ':')]),
          ('q95', (0, 12), [('q95', 'q95', 'tab:purple', '-')])),
    (1.0, ('Power [MW]', (0, None), [('nb1', 'NBI-1', 'r', '-'), ('nb2', 'NBI-2', 'tab:blue', '-'), ('ec', 'EC', 'tab:orange', '-'),
                                     ('prad', 'Prad', 'g', '-')]), None),
    (1.0, ('ne [1e19 m-3]', (0, None), [('ne', 'ne', 'tab:cyan', '-')]),
          ('W [kJ]', (0, None), [('wmhd', 'Wmhd', 'tab:red', '-'), ('wdia', 'Wdia', 'tab:red', ':')])),
    (1.0, ('betaN, betap', (0, None), [('betan', 'betaN', 'k', '-'), ('betap', 'betap', 'tab:blue', '--')]),
          ('li', (0.4, 1.8), [('li', 'li', 'g', '-')])),
    (1.0, ('Da [a.u.]', (0, None), [('da', 'Da', 'tab:pink', '-')]),
          ('RMP coil [kA]', None, [('rmp_t', 'RMP top J', 'k', '-'), ('rmp_m', 'mid J', 'gray', '--'), ('rmp_b', 'bottom J', 'tab:blue', ':')])),
    (1.3, 'mirnov', None),
    (1.3, 'ecei', None),
    (1.2, 'te', None),
]


def get_cmap(name):
    """Copy of a colour map (matplotlib < 3.5 : no matplotlib.colormaps, < 3.4 : no Colormap.copy())"""
    return copy.copy(matplotlib.colormaps[name] if hasattr(matplotlib, 'colormaps') else matplotlib.cm.get_cmap(name))


def spectrogram(t, y, df, fmax, overlap=0.5, max_col=None, y2=None, avg=0, fs=None, bad=None):
    """time [s], frequency [kHz], log10 power [f, t]; df : frequency step [Hz] (nearest power of 2 samples), fmax [kHz].
    t : times, or the first time if fs [Hz] is given
    max_col : the windows are moved further (up to no overlap) for long data, to limit the number of columns.
    y2 : cross power |<X Y*>| of y and y2, < > : average over the time avg [s] around each window.
         avg = 0 : |X Y*| of each window, as xspec() of fluctana (not one-sided : a constant factor)
    bad : samples without signal; windows that contain them are NaN"""
    if fs is None: t, fs = t[0], 1/np.median(np.diff(t))
    nps = int(np.clip(2**np.round(np.log2(fs/df)), 16, len(y)))
    hop = min(nps, max(1, int(round(nps*(1 - overlap))), len(y)//max_col if max_col else 1))
    opt = dict(fs=fs, nperseg=nps, noverlap=nps - hop, window='hann')
    if y2 is None:
        f, ts, p = signal.spectrogram(y - np.mean(y), **opt)
        keep = f <= fmax*1e3
    else:
        f, ts, X = signal.spectrogram(y - np.mean(y), mode='complex', **opt)
        keep = f <= fmax*1e3
        p = X*np.conj(signal.spectrogram(y2 - np.mean(y2), mode='complex', **opt)[2])
    bad_col = np.zeros(p.shape[1], dtype=bool)
    if bad is not None and np.any(bad):
        c = np.concatenate([[0], np.cumsum(bad)])
        i1 = np.arange(p.shape[1])*hop
        bad_col = c[i1 + nps] > c[i1]
        p[:, bad_col] = 0
    if y2 is not None:
        if avg > 0: p[1:-1] *= 2 # one-sided, as the power
        n, half = p.shape[1], int(round(avg*fs/hop/2)) # windows before and after
        if half > 0:
            p = p[keep].astype(complex); keep = keep[keep]; f = f[:len(keep)]
            c = np.concatenate([np.zeros((len(f), 1)), np.cumsum(p, axis=1)], axis=1)
            cn = np.concatenate([[0], np.cumsum(~bad_col)])
            i1, i2 = np.maximum(0, np.arange(n) - half), np.minimum(n, np.arange(n) + half + 1)
            p = (c[:, i2] - c[:, i1])/np.maximum(cn[i2] - cn[i1], 1)
        p = np.abs(p)
    p = np.log10(p[keep] + 1e-30)
    p[:, bad_col] = np.nan
    return t + ts, f[keep]*1e-3, p


def despike(y, fs, live, k=6.0):
    """Data without spikes of single channels : samples beyond k robust standard deviations above 100 kHz in one channel, or in two at
    the same time (+-5 us), are replaced by a straight line over +-4 us. Fast events of the plasma are seen by more channels.
    y [channel, time], live : channels in use. Returns the data and the list of spikes (channel, sample, height in sigma)."""
    y = np.array(y)
    h = signal.sosfiltfilt(signal.butter(4, min(1e5, 0.2*fs), 'highpass', fs=fs, output='sos'), y, axis=1)
    h = np.abs(h, out=h)
    sig = 1.4826*np.median(h, axis=1)
    sig = np.where(live & (sig > 0), sig, np.inf)[:, None]
    hit = h > k*sig
    if not hit.any(): return y, []
    wide = lambda x, us: ndimage.maximum_filter1d(x.astype(np.uint8), 2*int(round(us*1e-6*fs)) + 1, axis=1) > 0
    lone = hit & (wide(hit, 5).sum(axis=0) <= 2)
    bad, t, spikes = wide(lone, 4), np.arange(y.shape[1]), []
    for c in np.flatnonzero(lone.any(axis=1)):
        y[c, bad[c]] = np.interp(t[bad[c]], t[~bad[c]], y[c, ~bad[c]])
        i = np.flatnonzero(lone[c])
        for g in np.split(i, np.flatnonzero(np.diff(i) > 10e-6*fs) + 1):
            j = g[np.argmax(h[c, g])]
            spikes.append((int(c), int(j), float(h[c, j]/sig[c, 0])))
    return y, spikes


def als_baseline(y, dt, tau, p, itmax=50):
    """Baseline z of y (samples dt [s] apart) by asymmetric least squares (Eilers & Boelens 2005) :
    minimum of sum w (y - z)^2 + lam sum (second difference of z)^2, w = p where y > z, else 1 - p.
    tau [s] : lam = (tau/(2 pi dt))^4, so that with w = 1 a period tau is reduced to one half; independent of dt"""
    n = len(y)
    lam = (tau/(2*np.pi*dt))**4
    ab = np.zeros((3, n)) # upper diagonals of D'D, D : second difference
    ab[0, 2:], ab[1, 1:], ab[2] = 1, -4, 6
    ab[1, [1, -1]], ab[2, [0, -1]], ab[2, [1, -2]] = -2, 1, 5
    ab *= lam
    w = np.ones(n)
    for _ in range(itmax):
        a = ab.copy()
        a[2] += w
        z = solveh_banded(a, w*y)
        w0, w = w, np.where(y > z, p, 1 - p)
        if np.array_equal(w, w0): break
    return z


def radial_length(e, R, live, n, level=np.exp(-1)):
    """Radial correlation length of each channel of a row at each time, in the unit of R.
    e : signals [channel, time], R : positions, live : channels in use, n : samples of the window around each time
    The correlation coefficient (zero delay, averages of the window removed) is followed from the channel to its next live
    neighbours on each side, to the first distance where it is below the level (linear interpolation between the
    channels); average of the two sides. A side where it stays above the level up to the last channel is a lower
    limit : the distance to the last channel, or the length of the other side if that is longer."""
    nt = e.shape[1]
    n = int(np.clip(n, 3, nt))
    i1 = np.clip(np.arange(nt) - n//2, 0, nt - n)
    out = np.full(e.shape, np.nan)
    ch = np.flatnonzero(live)
    ch = ch[np.argsort(R[ch])]
    if len(ch) < 2: return out
    def wsum(v):
        c = np.concatenate([[0], np.cumsum(v, dtype=float)])
        return c[i1 + n] - c[i1]
    x = e[ch] - np.mean(e[ch], axis=1, keepdims=True)
    sx = np.array([wsum(v) for v in x])
    var = np.array([wsum(v**2) for v in x]) - sx**2/n
    cc = np.ones((len(ch), len(ch), nt), dtype=np.float32)
    with np.errstate(invalid='ignore', divide='ignore'):
        for a in range(len(ch)):
            for b in range(a):
                cc[a, b] = cc[b, a] = np.nan_to_num((wsum(x[a]*x[b]) - sx[a]*sx[b]/n)/np.sqrt(var[a]*var[b]))
    k = np.arange(nt)
    for a, c in enumerate(ch):
        side, found = [], []
        for js in (np.arange(a, len(ch)), np.arange(a, -1, -1)):
            if len(js) < 2: continue
            d, y = np.abs(R[ch[js]] - R[c]), cc[a, js]
            low = y < level
            hit = low.any(axis=0)
            j = np.where(hit, low.argmax(axis=0), 1) # first channel below the level
            y0, y1 = y[j - 1, k], y[j, k]
            f = (y0 - level)/np.where(hit, y0 - y1, 1)
            side.append(np.where(hit, d[j - 1] + f*(d[j] - d[j - 1]), d[-1]))
            found.append(hit)
        if len(side) == 2:
            p, q = side
            side = [np.where(found[0], p, np.maximum(p, q)), np.where(found[1], q, np.maximum(p, q))]
        out[c] = np.mean(side, axis=0)
    return out


def linear_spectra(x, y, fs, df):
    """Spectra of the reference x and the comparison y with the functions of fluctana, as 'Lin. spec. anal.' of fluctana_gui.py :
    frequency [kHz], cross power, coherence, cross phase [rad], number of segments. df : frequency step [Hz] (nearest power of 2 samples)"""
    import specs as sp # here : it needs sklearn, which the viewer does not
    nfft = max(16, int(2**np.round(np.log2(fs/df))))
    if len(x) < nfft: raise ValueError(f'ECEI time range too short for this frequency step ({len(x)} samples, {nfft} needed)')
    ax, X, wf = sp.fftbins(x, 1/fs, nfft, 'hann', 0.5)
    _, Y, _ = sp.fftbins(y, 1/fs, nfft, 'hann', 0.5)
    ok = np.any(X, axis=1)*np.any(Y, axis=1) # segments without signal : no coherence
    if not ok.any(): raise ValueError('no signal')
    X, Y = X[ok], Y[ok]
    return ax*1e-3, 2*sp.cross_power(X, Y, wf), sp.coherence(X, Y), sp.cross_phase(X, Y), len(X) # 2 : one-sided


def threshold(p, thres):
    """Thresholding of xspec() of fluctana : log10 power below min + thres*(max - min) is removed; also the colour limits."""
    lo, hi = np.nanmin(p), np.nanmax(p)
    return np.where(p < lo + thres*(hi - lo), -100, p), (lo + 0.3*(hi - lo), hi)


def draw_spectrogram(ax, t, f, p, clim, pct):
    """clim : colour limits; None : percentiles pct = [low, high] of p"""
    dt, df = t[1] - t[0], f[1] - f[0]
    if clim is None: clim = np.nanpercentile(p, pct)
    ax.imshow(p, extent=(t[0] - dt/2, t[-1] + dt/2, f[0] - df/2, f[-1] + df/2), origin='lower', aspect='auto',
              vmin=clim[0], vmax=clim[1], interpolation='none', cmap='viridis')
    ax.set_ylim(0, f[-1])


def spec_pad(df, avg=0):
    """Padding [s] of the data for the first and last windows; df : frequency step [Hz], avg : time of the average [s]"""
    return max(TPAD, 0.75/df + avg/2) # a window is up to sqrt(2)/df long


def mirnov_spectrogram(data, trange, df, fmax, avg, thres, **opt):
    """time, frequency, log10 power, colour limits of the data of kstar_io.mirnov_data (cross power if there is a second coil);
    as SpecData.spectrogram. df [Hz], fmax [kHz], avg [s], thres (None : no threshold)"""
    t, y, y2 = data
    ts, f, p = spectrogram(t, y, df, np.inf if thres is not None else fmax, y2=y2, avg=avg, **opt)
    ok = (ts >= trange[0])*(ts <= trange[1])
    ts, p, clim = ts[ok], p[:, ok], None
    if len(ts) < 2: raise ValueError('time range too short for this frequency step')
    if thres is not None: # min and max of all frequencies
        p, clim = threshold(p, thres)
        p, f = p[f <= fmax], f[f <= fmax]
    if len(f) < 2: raise ValueError('frequency step too large')
    return ts, f, p, clim


def not_used(auto_dead, clist, chosen):
    """ECEI channels that are not used. auto_dead : signal level too low, chosen : ((name, used), ...) set by hand, which goes first"""
    chosen = dict(chosen)
    return np.array([not chosen.get(c, not d) for c, d in zip(clist, auto_dead)], dtype=bool)


class EceiArray:
    """One device of a shot : positions [cm], rows (vertical, 1-24) and columns (radial, 1-8, column 1 at the largest R) and dead
    channels. src : kstar_ecei.EceiShot, slot : 0-2, number of the device"""
    nrow, ncol = NROW, NCOL
    def __init__(self, src, slot):
        self.src, self.slot, self.shot, self.dev = src, slot, src.shot, src.dev
        self.clist, self.approx_pos = src.clist, src.approx_pos # in the order of the rows
        self.cnum = [int(c[-4:]) for c in self.clist]
        self.R, self.z = src.R.reshape(NROW, NCOL)*100, src.z.reshape(NROW, NCOL)*100
        if not (np.isfinite(self.R).all() and np.isfinite(self.z).all()): # channels that are not in the file
            self.R = np.where(np.isfinite(self.R), self.R, np.nanmean(self.R, axis=0))
            self.z = np.where(np.isfinite(self.z), self.z, np.nanmean(self.z, axis=1)[:, None])
        self.auto_dead = src.offstd < 1e-3 # until data of a time range are read
        self.dead = self.auto_dead

    def select(self, chosen, auto_dead=None):
        """chosen : see not_used; auto_dead : of the time range in use"""
        if auto_dead is not None: self.auto_dead = auto_dead
        self.dead = not_used(self.auto_dead, self.clist, chosen)

    def channel_index(self, cnum):
        return (cnum//100 - 1)*NCOL + cnum % 100 - 1 if valid_channel(cnum) else None

    def adjacent(self, k):
        """Index of the live channel vertically nearest to the channel k (next row first); k if there is none."""
        col = [j for j in range(k % NCOL, len(self.cnum), NCOL) if j != k and not self.dead[j]]
        return min(col, key=lambda j: (abs(j - k), -j)) if col else k

    def pair(self, ref, cmp, cross):
        """Indices of the reference and the comparison channel (None : not used)."""
        k = self.channel_index(ref)
        if not cross: return k, None
        return k, self.adjacent(k) if cmp is None else self.channel_index(cmp)


def slow_signal(t0, fs, v):
    """Times and averages over 1 ms of the signals v [channel, sample], low passed at -fbase (if long enough)."""
    m = int(round(1e-3*fs))
    n = v.shape[1]//m
    y = v[:, :n*m].reshape(len(v), n, m).mean(axis=2, dtype=float)
    return t0 + ((np.arange(n) + 0.5)*m - 0.5)/fs, y, kio.low_pass(np.arange(n)*1e-3, y, args.fbase) if n > 10 else y


class SpecData:
    """dI/I of a few channels (the ones of the spectrogram) over the whole plasma, not filtered."""
    def __init__(self, arr, trange, norm):
        self.arr, self.trange, self.norm = arr, trange, norm
        self.y, self.bad, self.failed = {}, {}, set()
        self.t0, self.fs = None, None

    def read(self, k):
        """dI/I and samples without signal of the channel index k; dI/I has no meaning there (divided by ~0)."""
        src = self.arr.src
        i1, i2 = src.samples(self.trange)
        if (i2 - i1)/src.fs < 0.02: raise ValueError('no ECEI data in the plasma time range')
        v, t = src.volts([k], i1, i2), src.time(i1, i2)
        tb, level, base = slow_signal(t[0], src.fs, v)
        limit = max(args.dead, 0.2*np.median(level))
        bad = np.interp(t, tb, level[0]) < limit
        base = np.interp(t, tb, base[0]) if self.norm == 3 else np.full(len(t), np.mean(v))
        bad |= base < 0.2*args.dead
        y = np.where(bad, 0, v[0]/np.where(bad, 1, base) - 1)
        return k, float(t[0]), src.fs, y.astype(np.float32), bad

    def add(self, k, t0, fs, y, bad):
        self.y[k], self.bad[k], self.t0, self.fs = y, bad, t0, fs

    def spectrogram(self, k, k2, trange, df, fmax, avg, thres, **opt):
        """time, frequency, log10 power, colour limits in trange (None : all); df [Hz], fmax [kHz], avg [s]"""
        n = len(self.y[k])
        i1, i2 = 0, n
        if trange is not None: # with padding for the first and last windows
            pad = spec_pad(df, avg if k2 is not None else 0)
            i1, i2 = (int(np.clip(round((v - self.t0)*self.fs), 0, n)) for v in (trange[0] - pad, trange[1] + pad))
        if i2 - i1 < 100: raise ValueError('no data')
        bad = self.bad[k][i1:i2] if k2 is None else self.bad[k][i1:i2] | self.bad[k2][i1:i2]
        if np.all(bad): raise ValueError('no signal')
        t, f, p = spectrogram(self.t0 + i1/self.fs, self.y[k][i1:i2], df, np.inf if thres is not None else fmax, fs=self.fs,
                              y2=None if k2 is None else self.y[k2][i1:i2], avg=avg, bad=bad, **opt)
        if trange is not None:
            ok = (t >= trange[0])*(t <= trange[1])
            t, p = t[ok], p[:, ok]
        if len(t) < 2: raise ValueError('time range too short for this frequency step')
        if not np.any(np.isfinite(p)): raise ValueError('no signal')
        clim = None
        if thres is not None: # min and max of all frequencies
            p, clim = threshold(p, thres)
            f, p = f[f <= fmax], p[f <= fmax]
        if len(f) < 2: raise ValueError('frequency step too large')
        return t, f, p, clim


class EceiData:
    """All channels of a device in the ECEI time range of the Viewer (image and traces)."""
    def __init__(self, arr, trange, norm):
        self.arr, src = arr, arr.src
        self.nrow, self.ncol, self.R, self.z = arr.nrow, arr.ncol, arr.R, arr.z
        self.clist, self.cnum, self.approx_pos = arr.clist, arr.cnum, arr.approx_pos
        self.channel_index = arr.channel_index
        self.fs, pad = src.fs, BASE_PAD if norm == 3 else TPAD
        i1, i2 = src.samples((trange[0] - pad, trange[1] + pad))
        time = src.time(i1, i2) if i2 > i1 else np.zeros(0)
        if np.sum((time >= trange[0])*(time <= trange[1])) < 100:
            raise ValueError(f'no data in {trange[0]:g}-{trange[1]:g} s')
        v = src.volts(range(len(self.clist)), i1, i2) # [V]
        use = (time >= trange[0] - TPAD)*(time <= trange[1] + TPAD)
        if norm == 3:
            tb, _, slow = slow_signal(time[0], self.fs, v)
            base = lambda k: np.interp(time, tb, slow[k]) # time : after the next lines
        else:
            mean = np.mean(v, axis=1, dtype=float)
            base = lambda k: mean[k]
        time, v = time[use], v[:, use]
        self.tidx = (time >= trange[0])*(time <= trange[1])
        self.time = time[self.tidx]
        # signal level and dead channels, as find_bad_channel() of kstareceirt.py. Its limit for a saturated signal (sigstd) misses
        # channels that leave the saturation for a few samples, so also : more than half of the samples have the same value
        sig = v[:, self.tidx]
        self.siglev, self.sigstd = np.median(sig, axis=1), np.std(sig, axis=1, dtype=float)
        self.auto_dead = ((self.siglev <= args.dead) | (src.offstd > 0.3*self.siglev) # low signal
                          | (src.offstd < 1e-3) | (self.sigstd < 1e-3) # saturated, or no data
                          | (np.median(np.abs(sig - self.siglev[:, None]), axis=1) == 0))
        self.raw = np.zeros(v.shape, dtype=np.float32)
        for k in range(len(v)):
            b = base(k)
            good = b > 0.2*args.dead
            self.raw[k] = np.where(good, v[k]/np.where(good, b, 1) - 1, 0)
        out, rate = self._spikes(self.auto_dead)
        self.noisy = rate > 1000 # [1/s] a bad channel
        self.version = 0 # increased when the processed data change
        self.use(out)
        self.frange, self.options = None, None

    def _spikes(self, dead):
        """Spikes in single channels : where they are, and the data without them ; also the rate of each channel [1/s]."""
        clean, spikes = despike(self.raw, self.fs, ~dead)
        at = np.nonzero(clean != self.raw)
        ch = [c for c, i, _ in spikes if self.tidx[i]]
        return (dict(dead=dead, spike_at=at, spike_fix=clean[at], num_spikes=len(ch)),
                np.bincount(ch, minlength=len(self.clist))/len(self.time)*self.fs)

    # filtered data and envelope are computed in a thread by process(), and taken into use at once by use()
    def process(self, frange, env_opt, despiked, chosen):
        """Results for the band [kHz] and env_opt : low pass of the envelope [kHz], baseline time [ms] and p,
        window of the radial correlation length [ms]; despiked : without the spikes of single channels; chosen : see not_used;
        the data in use do not change."""
        out = dict(frange=[float(v) for v in frange], env_opt=env_opt, options=(env_opt, despiked, chosen))
        dead = not_used(self.auto_dead, self.clist, chosen)
        same = np.array_equal(dead, self.dead)
        if not same: out.update(self._spikes(dead)[0])
        env_fc, tau, p, lwin = env_opt
        if not same or self.options is None or (self.frange, self.options[1]) != (out['frange'], despiked):
            fix = {k: out.get(k, getattr(self, k)) for k in ('spike_at', 'spike_fix')}
            out.update(self._filter(*out['frange'], fix if despiked else None))
            good = out['std'][~dead]
            out['auto_clim'] = 3*np.median(good) if good.size > 0 and np.median(good) > 0 else 1.0
        e = out['env_abs'] if 'env_abs' in out else self.env_abs
        # fluctuation intensity : envelope low passed at env_fc [kHz] (0 : none), (I_env - I_base)/std in trange
        if 0 < env_fc*1e3 < self.fs/2:
            e = signal.sosfiltfilt(signal.butter(4, env_fc*1e3, btype='lowpass', fs=self.fs, output='sos'), e, axis=1)
        out['length_t'], out['length'], out['length_clim'] = self._length(e, lwin*1e-3, dead)
        base = self._baseline(e, tau*1e-3, p) if tau > 0 else np.mean(e[:, self.tidx], axis=1, keepdims=True, dtype=float)
        e = e[:, self.tidx]
        with np.errstate(invalid='ignore', divide='ignore'):
            out['env'] = np.nan_to_num((e - base)/np.std(e, axis=1, keepdims=True, dtype=float)).astype(np.float32)
        v = out['env'][~dead, ::20]
        top = float(np.percentile(v, 99.9)) if v.size > 0 else 0
        out['env_clim'] = top if top > 0 else 1.0 # with a baseline : colours from 0 to this value
        return out

    def unfiltered(self, k, despiked):
        """dI/I of the channel index k in the ECEI time range, not filtered; despiked : without the spikes of single channels."""
        x = self.raw[k]
        if despiked:
            x, on = x.copy(), self.spike_at[0] == k
            x[self.spike_at[1][on]] = self.spike_fix[on]
        return x[self.tidx]

    def _length(self, e, win, dead):
        """Times [s], radial correlation length [cm] of the envelope (channel, time), upper colour limit; win : window [s]."""
        i = np.flatnonzero(self.tidx)
        pad = int(TPAD/2*self.fs) # data for the first and last windows, without the filter edge effects
        i1, i2 = max(0, i[0] - pad), min(e.shape[1], i[-1] + 1 + pad)
        m = max(1, int(round(min(1e-5, win/10)*self.fs))) # the envelope is slow : averages over m samples
        n = (i2 - i1)//m
        y = e[:, i1:i1 + n*m].reshape(self.nrow, self.ncol, n, m).mean(axis=3)
        live = ~dead.reshape(self.nrow, self.ncol)
        out = np.concatenate([radial_length(y[r], self.R[r], live[r], int(round(win*self.fs/m))) for r in range(self.nrow)])
        t = self.time[0] + (i1 - i[0] + (np.arange(n) + 0.5)*m - 0.5)/self.fs
        good = out[np.isfinite(out)]
        return t, out.astype(np.float32), float(np.percentile(good, 99)) if good.size > 0 else 1.0

    def length_trace(self, ch, t=None):
        """Radial correlation length of the channels ch at the times t (None : all)."""
        t = self.time if t is None else t
        return np.array([np.interp(t, self.length_t, self.length[c]) for c in ch])

    def _baseline(self, e, tau, p):
        """Baseline of the envelope (padded time) in the ECEI time range, from averages over short bins."""
        i = np.flatnonzero(self.tidx)
        pad = int(TPAD/2*self.fs) # half of the padding : without the filter edge effects
        i1, i2 = max(0, i[0] - pad), min(e.shape[1], i[-1] + 1 + pad)
        tau = min(tau, 10*(i2 - i1)/self.fs) # longer : a straight line already
        m = max(1, int(round(max(20e-6, tau/1000)*self.fs))) # samples of a bin
        n = (i2 - i1)//m
        y = e[:, i1:i1 + n*m].reshape(len(e), n, m).mean(axis=2)
        tb = i1 + (np.arange(n) + 0.5)*m - 0.5 # sample number of the centre of each bin
        return np.array([np.interp(i, tb, als_baseline(v, m/self.fs, tau, p)) for v in y])

    def use(self, out):
        for k, v in out.items(): setattr(self, k, v)
        self.version += 1

    def _filter(self, fL, fH, fix):
        # zero phase Butterworth band pass filter [kHz]; fL = 0 : low pass, fH = 0 or above Nyquist : high pass
        nyq = self.fs/2e3
        if fL >= nyq: raise ValueError(f'Low cut must be below {nyq:g} kHz')
        if fH >= nyq: fH = 0
        if fL > 0 and fH > 0:
            if fL >= fH: raise ValueError('Low cut must be below High cut')
            wn, btype = [fL*1e3, fH*1e3], 'bandpass'
        elif fL > 0:
            wn, btype = fL*1e3, 'highpass'
        elif fH > 0:
            wn, btype = fH*1e3, 'lowpass'
        else:
            wn = None
        x = self.raw
        if fix is not None and len(fix['spike_fix']):
            x = x.copy()
            x[fix['spike_at']] = fix['spike_fix']
        sos = signal.butter(4, wn, btype=btype, fs=self.fs, output='sos') if wn is not None else None
        def job(y): # filtered dI/I, and its envelope
            if sos is not None: y = signal.sosfiltfilt(sos, y, axis=1)
            return y.astype(np.float32), np.abs(signal.hilbert(y, axis=1)).astype(np.float32)
        with ThreadPoolExecutor(min(8, os.cpu_count() or 1)) as pool:
            res = list(pool.map(job, np.array_split(x, self.nrow)))
        data = np.concatenate([d for d, _ in res])[:, self.tidx]
        std = np.std(data, axis=1, dtype=float) # standard deviation of the filtered dI/I of each channel
        return dict(data=data, std=std, env_abs=np.concatenate([e for _, e in res])) # envelope : padded time

    def index(self, t):
        """Index of the sample nearest to the time t."""
        i = int(np.clip(np.searchsorted(self.time, t), 1, len(self.time) - 1))
        return i - 1 if t - self.time[i - 1] < self.time[i] - t else i

    def intensity(self, idx, navg):
        i1 = max(0, idx - navg//2)
        i2 = min(len(self.time), i1 + max(1, navg))
        return np.mean(self.data[:, i1:i2], axis=1)

    def env_intensity(self, idx, navg):
        i1 = max(0, idx - navg//2)
        i2 = min(len(self.time), i1 + max(1, navg))
        return np.mean(self.env[:, i1:i2], axis=1)

    def correlation(self, idx, yref, nwin, nlag):
        # correlation coefficient of all channels with the reference signal yref (same time base) delayed by nlag samples
        nwin = max(nwin, 3)
        i1 = idx - nwin//2
        i1 = int(np.clip(i1, max(0, nlag), len(self.time) - nwin + min(0, nlag)))
        i2 = i1 + nwin
        x = self.data[:, i1:i2].astype(float)
        y = yref[i1 - nlag:i2 - nlag].astype(float)
        x = x - np.mean(x, axis=1, keepdims=True)
        y = y - np.mean(y)
        den = np.sqrt(np.sum(x**2, axis=1)*np.sum(y**2))
        with np.errstate(invalid='ignore', divide='ignore'):
            return np.sum(x*y, axis=1)/den, (self.time[i1], self.time[i2 - 1])

    # time traces of the channels ch : at each time the same value as intensity(), env_intensity(), correlation()
    def average_trace(self, x, navg):
        navg = max(1, navg)
        if navg == 1: return x
        n = x.shape[1]
        i1 = np.maximum(0, np.arange(n) - navg//2)
        i2 = np.minimum(n, i1 + navg)
        c = np.concatenate([np.zeros((x.shape[0], 1)), np.cumsum(x, axis=1, dtype=float)], axis=1)
        return (c[:, i2] - c[:, i1])/(i2 - i1)

    def correlation_trace(self, ch, yref, nwin, nlag):
        nwin, n = max(nwin, 3), len(self.time)
        lo, hi = max(0, nlag), n + min(0, nlag) # samples with both channel and delayed reference
        x = self.data[ch].astype(float)
        x -= np.mean(x, axis=1, keepdims=True)
        y = np.zeros(n)
        y[lo:hi] = yref[lo - nlag:hi - nlag] - np.mean(yref, dtype=float)
        i1 = np.clip(np.arange(n) - nwin//2, lo, hi - nwin)
        def wsum(v): # sum over the window of each time
            c = np.concatenate([np.zeros(v.shape[:-1] + (1,)), np.cumsum(v, axis=-1)], axis=-1)
            return c[..., i1 + nwin] - c[..., i1]
        sx, sy = wsum(x), wsum(y)
        vx, vy = wsum(x**2) - sx**2/nwin, wsum(y**2) - sy**2/nwin
        with np.errstate(invalid='ignore', divide='ignore'):
            return (wsum(x*y) - sx*sy/nwin)/np.sqrt(vx*vy)


def fill_dead(img):
    # fill NaN by the average of valid neighbors (repeated)
    img = img.copy()
    for _ in range(img.size):
        bad = np.isnan(img)
        if not bad.any() or bad.all():
            break
        pad = np.pad(img, 1, constant_values=np.nan)
        nb = np.stack([pad[:-2,1:-1], pad[2:,1:-1], pad[1:-1,:-2], pad[1:-1,2:]])
        cnt = np.sum(~np.isnan(nb), axis=0)
        with np.errstate(invalid='ignore'):
            avg = np.nansum(nb, axis=0)/cnt
        fill = bad*(cnt > 0)
        img[fill] = avg[fill]
    return img


def interp_image(R, z, img, method):
    # interpolation in the channel index space; (R, z) are interpolated linearly
    nrow, ncol = img.shape
    if method == 'cubic' and min(nrow, ncol) < 4: method = 'linear'
    if method == 'linear' and min(nrow, ncol) < 2 or np.isnan(img).all(): return None
    i, j = np.arange(nrow), np.arange(ncol)
    fi = np.linspace(0, nrow - 1, (nrow - 1)*UPSAMPLE + 1)
    fj = np.linspace(0, ncol - 1, (ncol - 1)*UPSAMPLE + 1)
    FI, FJ = np.meshgrid(fi, fj, indexing='ij')
    pts = np.column_stack([FI.ravel(), FJ.ravel()])
    out = []
    for v, m in [(R, 'linear'), (z, 'linear'), (fill_dead(img), method)]:
        out.append(RegularGridInterpolator((i, j), v, method=m)(pts).reshape(FI.shape))
    return out

#### ====================== GUI ======================
DRAG_MIN, DRAG_MAX = 5e-3, 0.2 # [s] Timeline : shorter is a click; longer is not loaded at once (memory)
CHANGED = '#fff3b0' # background of a field that is changed but not applied yet
X_RIGHT = 0.503 # Viewer : left edge of the images and the Te profile, in figure fraction
BAD = '#ffb3b3'     # background of a field that cannot be read
ENTER = ('<Return>', '<KP_Enter>') # Enter of the main keyboard and of the number pad (a different key for Tk)
MODIFIERS = 0x1c if sys.platform == 'darwin' else 0x0c # Control, Command, Option | Control, Alt (0x10 : Num Lock)
OFF = '#e6e6e6'     # background of a field that the current image mode does not use

def num(v):
    # text of a number in a field, without losing digits
    return f'{v:.10g}'

# key : (label, unit, kind, initial text)
FIELDS = {
    'shot':    ('Shot', '', 'int', str(args.shot)),
    't0':      ('ECEI time start', 's', 'float', num(args.trange[0])),
    't1':      ('ECEI time end', 's', 'float', num(args.trange[1])),
    'et0':     ('ECE time start', 's', 'float', num((args.etrange or args.trange)[0])),
    'et1':     ('ECE time end', 's', 'float', num((args.etrange or args.trange)[1])),
    'R0':      ('ECE R min', 'm', 'float', num(args.Rrange[0])),
    'R1':      ('ECE R max', 'm', 'float', num(args.Rrange[1])),
    'fL':      ('Low cut', 'kHz', 'float', '{:g}'.format(args.frange[0])),
    'fH':      ('High cut', 'kHz', 'float', '{:g}'.format(args.frange[1])),
    'ref':     ('Ref. channel', 'row column', 'int', f'{args.ref:04d}'),
    'avg':     ('Average', 'us', 'float', '5'),
    'win':     ('Corr. window', 'us', 'float', '200'),
    'lag':     ('Corr. lag', 'us', 'float', '0'),
    'clim':    ('Color limit', 'blank: auto', 'optfloat', ''),
    'row':     ('Radial array', 'row', 'int', str(args.ref//100 if args.row is None else args.row)),
    'envf':    ('Envelope low pass', 'kHz', 'float', '3'),
    'btau':    ('Baseline time', 'ms | p', 'float', '20'), # baseline of the envelope : asymmetric least squares
    'bp':      ('Baseline p', '', 'float', '0.01'),
    'lwin':    ('Length window', 'ms', 'float', '1'), # radial correlation length
    'ece_cm':  ('ECE 1 std =', 'cm', 'float', '0.4'),  # height of the traces on the R axis
    'ecei_cm':  ('ECEI 1 std =', 'cm', 'float', '0.4'),
    'corr_cm': ('Corr. 1, 1 cm =', 'cm', 'float', '1'),
    'span':    ('Time span', 'ms', 'float', '2'),
    'cmp':     ('Comp. channel', 'blank: auto', 'optint', ''),  # cross power with the reference channel
    'cavg':    ('Cross average', 'ms', 'float', '1'),
    'thres':   ('Threshold', '0 - 1', 'float', '0.5'), # cross power without average (Cross average 0)
    'sfmax':   ('Max. frequency', 'kHz', 'float', '150'), # ECEI and Mirnov spectrograms of both tabs, as cavg, thres, sdf
    'sdf':     ('Frequency step', 'kHz', 'float', '1'),
    'pL':      ('Color range low', '%', 'float', '50'), # percentiles of the log10 power (not for Cross average 0)
    'pH':      ('Color range high', '%', 'float', '95'),
    'time':    ('t =', 's', 'optfloat', ''),   # selected time and step, blank : no data
    'step':    ('step', 'us', 'float', '5'),
}
# ranges : two fields side by side; label : (key of the start, key of the end)
RANGES = {'ECEI time': ('t0', 't1'), 'ECE time': ('et0', 'et1'), 'ECE R': ('R0', 'R1')}
DATA_KEYS = ('shot', *(k for pair in RANGES.values() for k in pair)) # applied by Load
DEV_KEYS = ('ref', 'cmp', 'row') # each device has its own; the other fields are shared by the devices

QUANTITY = (('dI/I', 'dI/I'), ('dI/I / std', 'std'), ('envelope', 'env'), ('corr. coef.', 'corr'),
            ('radial corr. length', 'length'))

FIELD_HELP = """
Fields
  Enter (or leaving the field, e.g. by a click anywhere else) applies a value.
  Escape puts the value in use back.
  white : in use     yellow : changed, not applied yet
  red   : cannot be used     gray : not used by the selected quantity"""

HELP = { # help page of each group
    'Data': """Data to read. These fields are applied together with [Load] (or Enter).

  Shot       shot number
  ECEI time  start | end of the ECEI data [s]. A long range (> 0.2 s) needs large
             memory and time (1 MHz, 192 channels of each device)
  ECE time   start | end of the ECE data [s] ; [Full] in Traces shows this range
  ECE R      min | max R of the ECE channels [m]
  Devices    the ECEI devices to read : GT, GR, HT (shots before 19392 : L, H, G)

  [Load]    reads ECE and ECEI, then applies the filter. During another job it is
            done after that one. The selected time stays if it is in the new range.
            hdf5 files : a few seconds for each device ; without them the
            MDSplus server is used (shots after 35000), which is slower
  [Reset]   puts back the values of the last Load
  [Channels...]  window to choose the ECEI, ECE and Mirnov channels ([?] there)

The text below the buttons lists the devices with the number of channels in use.

'approximate positions' : the operation parameters (LO frequency, lens) of the shot are not
in the MDSplus tree, so those of the shots around 37389 and the TF current of the shot
are used. The real R and z can be very different.

Field colours
  white : in use     yellow : changed, not applied yet     red : cannot be used""",
    'Device': """The active device, and the channels selected for it. Each device keeps its own values ;
all other groups are shared by the three devices.

  GT / GR / HT     active device : the ECEI traces, the ECEI spectrograms of both tabs and
                   [PLOT cross power, coherence, phase] are of this device. Its title is
                   bold in the image panels. A click on an image makes that device active too
  Ref. channel     channel number, row (01-24) and column (01-08), e.g. 1204 ; or click the
                   image. Star in the image, red in the traces. The correlation
                   coefficient of each device is calculated with its own reference ; Layout
                   combined (Image) : all devices with the one of the active device
  Comp. channel    second channel of the cross power ; blank : the live channel vertically
                   adjacent to the reference. Diamond in the image
  Radial array     row (1-24) of the trace panel, dots in the image. Each channel is drawn at
                   its R [cm].
                   0 : vertical average. The quantity of the image is averaged over all rows
                   at each radial position, without dead channels. The rows cover
                   about 40 cm, so a structure with a poloidal phase cancels
""" + FIELD_HELP,
    'Channels': """Channels in use. ECEI and ECE are applied at once, without Load.

  ECEI    a tab for each device, check boxes at the positions of the array (as in the image :
          high z at the top, small R at the left). Unchecked channels are filled from their
          neighbors in the image and crossed there, gray in the traces, and left out of the
          vertical average, the radial correlation length, the automatic color
          limits and the choice of the comparison channel.
          At first a channel is unchecked by the rules of kstareceirt.py : signal level below
          -dead (0.01 V), noise of the offset more than 30 % of the signal level, or no
          fluctuation of the offset or of the signal (below 1 mV : saturated). In addition :
          more than half of the samples have the same value (saturated most of the time).
          The check boxes go before that rule.
            [Automatic]       back to that rule
            [Without orange]  switches off the channels with many spikes
            title of a row or a column : switches its channels that have a signal
  ECE     unchecked channels are not used in the ECE traces and the Te profile. The Te traces
          of the Timeline tab do not depend on it
  Mirnov  coil 1 and coil 2 of the spectrograms of both tabs ; [Apply] reads them (about
          10 s). MC1T : toroidal array, MC1P : poloidal array.
          Colours : see the text in the window. A normal level does not prove that a
          coil works ; compare its spectrogram with the one of a neighbor

ECEI and ECE choices are kept for each shot, the Mirnov coils for all shots, until the
program is closed. Start with other coils : option -mirnov MC1T02 MC1T03""",
    'Filter (ECEI)': """Band pass filter of ECEI dI/I (4th order Butterworth, zero phase).

  Low cut   [kHz]  0 : no low cut  (low pass only)
  High cut  [kHz]  0 : no high cut (high pass only)
  both 0 : no filter

  Remove single-channel spikes   samples more than 6 standard deviations away (above
                   100 kHz) in one or two channels only are replaced by a straight line
                   over +-4 us before the filter, which would spread them to a wave
                   packet of the band. Off at the start. The number is the one of the
                   loaded ECEI time range, all devices. Channels with more than one spike
                   per ms have another problem ; their number is given below the buttons of
                   Data and they can be switched off with [Channels...]

The raw data stay in memory and every change is computed from them, so the
band can be widened again without [Load].
The filter is used by every quantity. The spectrograms use neither the filter nor the
spike removal ; [PLOT cross power, coherence, phase] uses the spike removal,
and the filter for the envelope only.
""" + FIELD_HELP,
    'Quantity (image & traces)': """Quantity shown in BOTH the ECEI images (all devices) and the ECEI traces. The trace of a channel
at the selected time (red line) is the value of that channel in the image.

  dI/I         filtered dI/I
  dI/I / std   filtered dI/I divided by its standard deviation over the ECEI time
               range, channel by channel
  envelope     fluctuation intensity : I_env = |hilbert(filtered dI/I)|, low
               passed, then (I_env - I_base)/std, std : of I_env over the ECEI time
               range. I_base : baseline of each channel (Baseline below)
  corr. coef.  correlation coefficient of the filtered dI/I with the reference
               channel, in a window around each time
  radial corr. length  [cm]  of the envelope. The correlation coefficient of I_env
               of a channel with the other channels of its row (zero delay, in
               the Length window around each time) is followed from the channel to
               both sides ; length = distance in R where it falls to 1/e (linear
               between the channels), average of the two sides. If it does not
               fall to 1/e before the last channel, the length is a lower limit.
               Dead channels are skipped.
               Noise shortens it : noise of a channel is not correlated with the
               next one. Channels without any correlation give about 0.7 - 0.9 of the
               channel spacing (window 1 ms), not 0. Compare two times only if
               the signal is well above the noise in both

  Average            [us]   average around each time (not for corr. coef. and
                            radial corr. length) ;
                            shaded in the trace panel
  Envelope low pass  [kHz]  envelope and radial corr. length ; 0 : none
  Baseline      [ms] | p    envelope only ; baseline by asymmetric least squares : a
                            smooth curve under the bursts. A point above the curve has
                            the weight p, a point below it 1 - p.
                            time : slower changes than this belong to the baseline ;
                            take it longer than the bursts. 0 : no baseline, the
                            average <I_env> over the ECEI time range is subtracted
                            p (0 - 0.5) : smaller = closer to the lower edge
  (reference channel : group Device)
  Corr. window       [us]   corr. coef. only ; shaded in the trace panel. Take it
                            longer than a few periods of the low cut frequency
  Corr. lag          [us]   corr. coef. only ; the reference is delayed by this time
  Length window      [ms]   radial corr. length only ; shaded in the trace panel.
                            Longer : less random, coarser in time. Take it several
                            times longer than 1/(3 x Envelope low pass)
""" + FIELD_HELP,
    'Image': """Drawing of the ECEI images at the selected time. The three images have the same scale and
the same z axis ; the device at the smallest R is at the left.

  Layout         separate : one image for each device, with its own color limit and its own
                 reference channel
                 combined : all devices in one (R, z) image, with one color limit and one
                 reference channel : Ref. channel of the active device (star). Click
                 any channel to make it the reference, also for corr. coef. of the other
                 devices. The space between the devices stays empty. Devices at another
                 toroidal angle see another phase of a rotating mode. If two devices
                 overlap in R, separate images are shown

  Interpolation  none   : one colour cell for each channel
                 linear, cubic : smooth image ; dead channels are filled with the
                 average of their neighbors first
  Color limit    the colours cover -limit to +limit in all images ; blank : auto,
                 for each device
                 (dI/I : 3 x median std, dI/I / std : 3, corr. coef. : 1).
                 envelope with a baseline : other colours, from 0 to limit ;
                 blank : 99.9 percentile of all live channels in the ECEI time
                 range (Baseline 0 : -limit to +limit, blank : 3).
                 radial corr. length : from 0 to limit [cm] ; blank : 99
                 percentile of the ECEI time range. Set it to compare shots or
                 times with the same colours

Image marks : star = reference channel, diamond = comparison channel of the cross
              power spectrogram, x = dead channel,
              dots = radial array of the trace panel.
Click the image to choose the reference channel.
""" + FIELD_HELP,
    'Traces': """Drawing of the ECE traces and, below, of the ECEI traces : one radial array (row) of the active
device, both chosen in Device. The quantity of the ECEI traces is the one of the image.

  Height of the traces, in cm of the R axis. A larger value makes the traces larger ;
  the image does not change.
  ECE 1 std =    height of 1 std of each ECE channel (std over the ECE time range)
  ECEI 1 std =    dI/I / std, envelope : height of 1 std of each channel
                 dI/I : height of the median std of the live channels (the same scale
                 for all channels)
  Corr. 1, 1 cm =  corr. coef. : height of a coefficient of 1,
                 radial corr. length : height of a length of 1 cm

  Time span      width [ms] of [Zoom]

  [Zoom]  shows 'Time span' around the selected time
  [Full]  shows the ECE time range
          Back and Home of the toolbar return to the previous and to the first view

The ECE and ECEI trace panels and the spectrograms have the same time axis ; zoom and
pan of the toolbar move all. Light gray traces are dead channels, the red one is the reference.
""" + FIELD_HELP,
    'Spectrograms': """Spectrograms (log10 power) at the top of the Viewer tab, and in the Timeline tab.

  Mirnov  coils, over the ECE time range (Timeline : the whole
          plasma) :
            cross power  |<X Y*>| of coil 1 and coil 2 ([Channels...] of Data)
            one coil     power of coil 1 (also used if there is no data of coil 2)
  ECEI    dI/I of the active device, over the ECE time range (Timeline : the whole plasma) :
            cross power  |<X Y*>| of the reference and the comparison channel
            ref. power   power of the reference channel (both : group Device)

The ECEI spectrogram has its own data : only the reference and the comparison channel,
over the whole plasma. The images and the traces use all channels, over the ECEI time
range of Data only.
Gray : no ECEI signal (level below 20 % of the typical one, e.g. cut-off).

Both are computed from the raw data, so the ECEI filter does not change them ; the
dashed lines show the filter band. They share the time axis of the traces.

  The fields below are shared by the ECEI and Mirnov spectrograms of both tabs
  (Cross average and Threshold : by their cross power).
  Cross average    [ms]   X Y* (complex) is averaged over this time around each
                          window before the absolute value is taken, so that what is
                          not common to both channels cancels. Longer : less noise,
                          coarser in time. An average shorter than the spacing of
                          the windows does nothing
                          0 : no average. |X Y*| of each window with the threshold
                          below, as xspec() of fluctana
  Threshold        [0-1]  only for Cross average 0. log10 |X Y*| below
                          min + threshold x (max - min) is removed (min, max : all
                          frequencies and all times of that spectrogram, so the
                          Timeline and the Viewer can differ). 0 : none. The colours start at
                          0.3, so that a value up to 0.3 changes little
  Max. frequency   [kHz]  top of the frequency axis (up to half the sampling rate :
                          500 kHz, or 250 kHz of older shots ; the Mirnov data are
                          reduced to 500 kHz : up to 250 kHz)
  Frequency step   [kHz]  smaller : finer in frequency, coarser in time. The window
                          is about 1/step long (1 kHz : 1 ms), nearest power of 2
                          samples

  Color range      [%]    low - high : the colours run between these percentiles of
                          the log10 power of each spectrogram (frequencies up to
                          Max. frequency). Lower high : weak structures are brighter,
                          but strong ones saturate. Higher low : darker background.
                          Not used by a cross power with Cross average 0 : its
                          colours run from min + 0.3 x (max - min) to max

  [PLOT cross power, coherence, phase]   spectra of the reference and the comparison
  channel in a separate window, as 'Lin. spec. anal.' of fluctana_gui.py.
    Spectra of    signal, over the ECEI time range of Data ; Quantity does not change it
                  dI/I     : not filtered
                  envelope : |hilbert(filtered dI/I)| of the band of Filter, for the slow
                             modulation of the fluctuation level ; 'Envelope low pass' and
                             'Baseline' are not used. Take a smaller Frequency step
                             (e.g. 0.1 kHz) and a longer ECEI time range
                  both without spikes if 'Remove single-channel spikes' is on
    segments      hann window, overlap 0.5, length from Frequency step (nearest power of
                  2 samples). The average is over all segments : a longer time range has
                  less noise. Cross average and Threshold are not used
    cross power   |<X Y*>|, X : reference, Y : comparison channel
    coherence     |<X Y*/(|X||Y|)>|, normalized in each segment as in fluctana. Dashed :
                  1/sqrt(number of segments), the level of channels that are not coherent
    cross phase   phase of <X Y*> [rad]
  Max. frequency is the first view ; the toolbar shows the other frequencies. While the
  window is open, another signal, device, channel, time range, shot, step
  or spike removal is added to the plots.
  [Clear] removes all spectra.
""" + FIELD_HELP,
    'Te profile': """ECE Te profile at the selected time (below the ECEI images).

  Te              absolute Te [keV] ; gray : average over the ECE time range
  (Te-<Te>)/<Te>  relative change [%] of each channel from its average <Te> over
                  the ECE time range. 0 : same as the average

<Te> depends on the ECE time range : a shorter range shows faster changes only.
The vertical axis is the same at all times of the loaded range. In the relative
plot it covers 99 % of the values, so a short spike (e.g. at an ELM) can go out of
the panel. Shaded : R range of
each ECEI device (cold resonance).
The channels are those of the 'ECE R' range of Data (R : 2nd harmonic cold resonance), without
the ones that have no signal. Channels with a wrong calibration are not
removed : uncheck them with [Channels...] of Data.""",
    'Time': """Selected time : the red line in the four time panels, and the time of the image and
of the ECE Te profile. The bar is below the plots.

  click or drag in a time panel  choose the time (all panels follow the mouse)
  t =   [s]                      type a time in the ECEI time range
  [<] [>]                        previous / next step
  [Play]                         run through the time ; at the end, from the start again
  step  [us] , [/2] [x2]         change the step

Keys (outside the entry fields ; Escape or a click on a plot leaves a field)
  left / right  or  a / d        previous / next step
  up / down     or  w / x        step x2 / step /2
  space                          play / pause""",
    'Timeline': """Main plasma parameters of the whole shot. They are read when a new shot is loaded.
This tab is shown first.

  1  Ip and its target (dotted), q95 (EFIT tree : -efit)
  2  NBI-1, NBI-2 and EC power (sum of the sources), radiated power (IRVB)
  3  density (TCI), Wmhd (EFIT) and diamagnetic energy (dotted)
  4  betaN, betap, li (EFIT)
  5  Dalpha (POL_HA59), currents of the RMP coils J (top, middle, bottom)
  6  spectrogram of the Mirnov coils (log10 ; cross power of two coils, or power of one),
     with the values of the group Spectrograms
  7  ECEI spectrogram of two channels of the active device (cross power, or power of the
     reference channel) over the whole plasma, with the values of the group Spectrograms.
     Gray : no ECEI signal
  8  ECE Te at three radial positions

  cyan band   ECEI time range of the Viewer          red line   selected time

  drag     (orange band) uses the range for ECEI time and ECE time, loads it and opens the Viewer tab.
           A range longer than 0.2 s only fills the fields : press [Load] to read it.
  click    selects the time, if it is in the loaded ECEI time range

Zoom and pan of the toolbar act on the time axis of all panels. While one of them
is on, drag and click do not choose a time.
Panels without data say so (the signals come from the KSTAR MDSplus server).""",
}


def parse(kind, text):
    """Value of a field text ; ValueError if it cannot be read."""
    s = text.replace(',', ' ').split()
    if kind.startswith('opt'):
        if not s: return None
        kind = kind[3:]
    v = [float(x) for x in s]
    if not np.all(np.isfinite(v)): raise ValueError
    if kind == 'int':
        if len(v) != 1 or not v[0].is_integer(): raise ValueError
        return int(v[0])
    if len(v) != 1: raise ValueError
    return v[0]


class Toolbar(NavigationToolbar2Tk):
    def save_figure(self, *args):
        """The dialog starts in FIG_DIR."""
        os.makedirs(FIG_DIR, exist_ok=True)
        matplotlib.rcParams['savefig.directory'] = FIG_DIR
        return super().save_figure(*args)


class ViewerToolbar(Toolbar):
    """Home, Back and Forward act on the time panels only; the right side is placed again for the layout in use."""
    app = None
    def push_current(self):
        super().push_current()
        for a in self.app.right_axes: self._nav_stack().pop(a, None)

    def _update_view(self):
        super()._update_view()
        if self.app.datas: self.app._place_images(self.app.combined())
        self.app.draw_all()


class App:
    def __init__(self, root):
        self.root = root
        root.title('KSTAR ECEI GUI')
        self.bold = tk.font.nametofont('TkDefaultFont').copy()
        self.bold.configure(weight='bold')

        # the three devices, by their number (slot) 0-2
        self.names = ke.devices(args.shot)
        self.slot = self.names.index(args.dev[0]) if args.dev else 0 # the active one
        self.arrs, self.specs, self.datas = {}, {}, {} # channels and spectrogram data of the shot of the Timeline; loaded data
        self.sel = [{k: parse(FIELDS[k][2], FIELDS[k][3]) for k in DEV_KEYS} for _ in range(3)] # fields of the devices that are not active
        self.ece = None
        self.ece_off, self.chan_set = {}, {} # shot : names of the ECE channels that are not used; {ECEI channel: used}, set by hand
        self.coils = tuple(c.upper() for c in args.mirnov) # Mirnov coils in use
        self.coil_level = {} # shot : signal of all coils
        self.want_coils, self.want_level = None, False # to be read after the current job
        self.coil_job = None # coils that are being read
        self.ecei_vars = {} # check boxes of each device
        self.chan_win, self.coil_vars = None, None # window to choose the channels; Mirnov coils chosen there
        self.mir_all = None # Mirnov data of the shot of the Timeline
        self.tl_failed = False # the Timeline could not be read (no connection)
        self.shot, self.etrange, self.Rrange = None, None, None
        self.idx, self.step = 0, 1
        self.playing, self.play_job = False, None
        self.busy, self.jobs = False, queue.Queue()
        self.loading, self.load_pending = None, None # values being loaded; (values, view) to load next
        self.vars, self.ents, self.applied = {}, {}, {}
        self.help_win = None
        self.lin_win, self.lin_keys = None, [] # window of the spectra, and what is plotted there
        self.filter_pending = False

        self._build_left()
        self._build_right()
        for k, (_, _, kind, text) in FIELDS.items():
            self.applied[k] = parse(kind, text)
            self._mark(k)
        self._mode_state()
        root.bind('<Key>', self.on_key)
        root.bind_all('<Button-1>', self.leave_entry, add='+')
        root.report_callback_exception = self.on_error
        root.protocol('WM_DELETE_WINDOW', self.quit)
        root.geometry(f'{min(1650, root.winfo_screenwidth() - 60)}x{min(1080, root.winfo_screenheight() - 110)}+40+30') # menu bar, title bar
        root.after(100, self._poll)
        self.load()

    # ------------------------------------------------------------- devices
    arr = property(lambda self: self.arrs.get(self.slot)) # of the active device ; None : not loaded
    spec = property(lambda self: self.specs.get(self.slot))
    ecei = property(lambda self: self.datas.get(self.slot))

    def channel(self, slot, key):
        """Field of DEV_KEYS of a device."""
        return self.applied[key] if slot == self.slot else self.sel[slot][key]

    def set_device(self, slot):
        """Another active device : its channels in the fields, the same time."""
        if self.datas and slot not in self.datas:
            self.dev_var.set(self.slot)
            self.set_status(f'{self.names[slot]} is not loaded (Devices of Data, then Load)', 'error'); return
        self.dev_var.set(slot)
        if slot == self.slot: return
        self.sel[self.slot] = {k: self.applied[k] for k in DEV_KEYS}
        self.slot = slot
        for k in DEV_KEYS:
            self.applied[k] = self.sel[slot][k]
            self.vars[k].set(self.field_text(k))
            self._mark(k)
        if self.ecei is not None:
            if self.applied['time'] is not None: self.idx = self.ecei.index(self.applied['time'])
            self.step = self.step_samples(self.applied['step'])
        self.update()

    def overlap(self):
        """Names of two loaded devices that see the same R; None if there are none."""
        d = sorted(self.datas.values(), key=lambda b: b.R.min())
        return next(((a.arr.dev, b.arr.dev) for i, a in enumerate(d) for b in d[i + 1:] if a.R.max() >= b.R.min()), None)

    def combined(self):
        """True if the devices are drawn in one image. Then the reference channel of the active device is the one of all devices."""
        return self.layout.get() == 'combined' and self.overlap() is None

    def show_layout(self, comb):
        """Panels of the layout; the hidden ones must not take the zoom and pan of the toolbar."""
        for axes, on in (((*self.img_axes, *self.caxes), not comb), ((self.comb_ax, self.comb_cax), comb)):
            for a in axes: a.set_visible(on); a.set_navigate(on)

    def _layout_changed(self):
        self.update()
        self.check_layout()

    def check_layout(self):
        """Message if the combined image cannot be used."""
        if self.layout.get() == 'combined' and self.overlap():
            self.set_status('{} and {} overlap in R : separate images are shown, each with its own ref. channel'.format(*self.overlap()), 'warn')

    def set_names(self, shot):
        """Names of the devices of this shot."""
        self.names = ke.devices(shot)
        for w in (*self.dev_radio, *self.dev_check): w.configure(text=self.names[w.slot])

    # ------------------------------------------------------------- layout
    def _lframe(self, parent, title):
        """LabelFrame with a bold title and a '?' button for the help page of the group."""
        hdr = ttk.Frame(parent)
        ttk.Label(hdr, text=title, font=self.bold).pack(side='left')
        tk.Button(hdr, text='?', width=1, padx=2, pady=0, font=self.bold,
                  command=lambda: self.show_help(title)).pack(side='left', padx=(6, 0))
        g = ttk.LabelFrame(parent, labelwidget=hdr, padding=6)
        g.pack(fill='x', pady=3)
        return g

    def _field(self, parent, row, key, width=12):
        """label | entry | unit"""
        label, unit = FIELDS[key][:2]
        ttk.Label(parent, text=label).grid(row=row, column=0, sticky='w', padx=(2, 6))
        self._entry(parent, key, width).grid(row=row, column=1, sticky='we', pady=1)
        ttk.Label(parent, text=unit, foreground='gray').grid(row=row, column=2, sticky='w', padx=(4, 2))

    def _range_field(self, parent, row, label, width=8, keys=None, sep='-'):
        """label | start entry - end entry | unit"""
        keys = keys or RANGES[label]
        ttk.Label(parent, text=label).grid(row=row, column=0, sticky='w', padx=(2, 6))
        f = ttk.Frame(parent)
        f.grid(row=row, column=1, sticky='we', pady=1)
        self._entry(f, keys[0], width, keys).pack(side='left', fill='x', expand=True)
        ttk.Label(f, text=sep).pack(side='left', padx=3)
        self._entry(f, keys[1], width, keys).pack(side='left', fill='x', expand=True)
        ttk.Label(parent, text=FIELDS[keys[0]][1], foreground='gray').grid(row=row, column=2, sticky='w', padx=(4, 2))

    def _entry(self, parent, key, width, marks=None):
        """Entry of a field; marks : fields whose colour is checked again when the text changes."""
        var = tk.StringVar(value=FIELDS[key][3])
        ent = tk.Entry(parent, textvariable=var, width=width, justify='right', relief='solid', bd=1,
                       disabledbackground=OFF)
        var.trace_add('write', lambda *_: [self._mark(k) for k in marks or (key,)])
        if key in DATA_KEYS:
            for k in ENTER: ent.bind(k, lambda e: self.load())
        else:
            for k in ENTER: ent.bind(k, lambda e: self.apply(key))
            ent.bind('<FocusOut>', lambda e: self.apply(key))
        ent.bind('<Escape>', lambda e: self.revert(key))
        self.vars[key], self.ents[key] = var, ent
        return ent

    def field_text(self, key):
        """Text of the value in use."""
        v = self.applied[key]
        if v is None: return ''
        if key in ('ref', 'cmp'): return f'{v:04d}'
        return str(v) if FIELDS[key][2].endswith('int') else f'{v:.6f}' if key == 'time' else num(v)

    def revert(self, key):
        """Escape in a field : the value in use again, and the keys go to the viewer."""
        self.vars[key].set(self.field_text(key))
        self._mark(key)
        self.focus_plot()

    def focus_plot(self):
        """Keyboard focus to the plot of the shown tab."""
        tab = self.nb.select()
        w = {str(self.tl_tab): self.tl_canvas.get_tk_widget(), str(self.view_tab): self.canvas.get_tk_widget()}.get(tab, self.log)
        w.focus_set()

    def leave_entry(self, event):
        """A click outside a field leaves it, so that its value is applied (buttons and labels do not take the focus)."""
        try:
            w = self.root.focus_get()
        except KeyError: # a widget of Tk itself, e.g. a menu
            return
        if isinstance(w, tk.Entry) and event.widget is not w: self.focus_plot()

    def _hint(self, parent, row, text):
        ttk.Label(parent, text=text, foreground='gray').grid(row=row, column=0, columnspan=3, sticky='w', padx=(2, 0))

    def _build_left(self):
        # status bar over the whole width, packed first so that it is never pushed out of the window
        stat = ttk.Frame(self.root, padding=(8, 2, 8, 4))
        stat.pack(side='bottom', fill='x')
        self.prog = ttk.Progressbar(stat, mode='indeterminate', length=80)
        self.prog.pack(side='left')
        self.status = ttk.Label(stat, text='')
        self.status.pack(side='left', padx=8)

        # two columns : data, filter, time | what is plotted and how
        self.left = ttk.Frame(self.root, padding=6)
        self.left.pack(side='left', fill='y')
        col1, col2 = ttk.Frame(self.left), ttk.Frame(self.left)
        col1.pack(side='left', fill='y')
        col2.pack(side='left', fill='y', padx=(6, 0))

        g = self._lframe(col1, 'Data')
        self._field(g, 0, 'shot')
        for r, label in enumerate(RANGES, start=1):
            self._range_field(g, r, label)
        ttk.Label(g, text='Devices').grid(row=4, column=0, sticky='w', padx=(2, 6))
        f = ttk.Frame(g)
        f.grid(row=4, column=1, columnspan=2, sticky='w', pady=1)
        self.dev_on = [tk.BooleanVar(value=args.dev is None or n in args.dev) for n in self.names] # to be read by Load
        self.dev_check = [ttk.Checkbutton(f, text=n, variable=v) for n, v in zip(self.names, self.dev_on)]
        for i, w in enumerate(self.dev_check):
            w.slot = i
            w.pack(side='left', padx=(0, 8))
        btn = ttk.Frame(g)
        btn.grid(row=5, column=0, columnspan=3, sticky='w', pady=(4, 0))
        ttk.Button(btn, text='Load', command=self.load).pack(side='left')
        ttk.Button(btn, text='Reset', command=self.reset).pack(side='left', padx=4)
        ttk.Button(btn, text='Channels...', command=self.show_channels).pack(side='left')
        self.info = ttk.Label(g, text='no shot loaded', foreground='gray', wraplength=270, justify='left')
        self.info.grid(row=6, column=0, columnspan=3, sticky='w', pady=(4, 0))
        key = ttk.Frame(g)
        key.grid(row=7, column=0, columnspan=3, sticky='w', pady=(4, 0))
        for bg, txt in (('white', 'in use'), (CHANGED, 'not applied'), (BAD, 'bad value')):
            tk.Label(key, text='    ', bg=bg, relief='solid', bd=1).pack(side='left', padx=(0, 3))
            ttk.Label(key, text=txt, foreground='gray').pack(side='left', padx=(0, 8))

        g = self._lframe(col1, 'Filter (ECEI)')
        self._field(g, 0, 'fL')
        self._field(g, 1, 'fH')
        self._hint(g, 2, '0: no cut on that side')
        self.despike = tk.BooleanVar(value=False)
        self.spike_btn = ttk.Checkbutton(g, text='Remove single-channel spikes', variable=self.despike, command=self.process)
        self.spike_btn.grid(row=3, column=0, columnspan=3, sticky='w', padx=(2, 0), pady=(3, 0))

        g = self._lframe(col1, 'Spectrograms')
        self.spec_mode = tk.StringVar(value='cross')
        f = ttk.Frame(g)
        f.grid(row=0, column=0, columnspan=3, sticky='w', pady=(0, 4))
        self.mir_mode = tk.StringVar(value='cross')
        for r, (name, var, last) in enumerate((('ECEI', self.spec_mode, ('ref. power', 'ref')),
                                               ('Mirnov', self.mir_mode, ('one coil', 'one')))):
            ttk.Label(f, text=name).grid(row=r, column=0, sticky='w', padx=(2, 8))
            for c, (txt, val) in enumerate((('cross power', 'cross'), last), start=1):
                ttk.Radiobutton(f, text=txt, value=val, variable=var,
                                command=self._mode_changed).grid(row=r, column=c, sticky='w', padx=(0, 10))
        for r, k in enumerate(('cavg', 'thres', 'sfmax', 'sdf'), start=1):
            self._field(g, r, k)
        self._range_field(g, 6, 'Color range', width=5, keys=('pL', 'pH'))
        ttk.Button(g, text='PLOT cross power, coherence, phase', command=self.plot_spectra).grid(
            row=8, column=0, columnspan=3, sticky='we', pady=(2, 0))
        self.lin_mode = tk.StringVar(value='dI/I') # signal of the spectra, not related to Quantity
        f = ttk.Frame(g)
        f.grid(row=7, column=0, columnspan=3, sticky='w', pady=(4, 0))
        ttk.Label(f, text='Spectra of').pack(side='left', padx=(2, 8))
        for val in ('dI/I', 'envelope'):
            ttk.Radiobutton(f, text=val, value=val, variable=self.lin_mode).pack(side='left', padx=(0, 10))

        self.mode = tk.StringVar(value=args.mode)
        self.interp = tk.StringVar(value=args.interp)
        g = self._lframe(col2, 'Device') # each device has its own values of these fields
        self.dev_var = tk.IntVar(value=self.slot)
        f = ttk.Frame(g)
        f.grid(row=0, column=0, columnspan=3, sticky='w', pady=(0, 4))
        self.dev_radio = [ttk.Radiobutton(f, text=n, value=i, variable=self.dev_var, command=lambda: self.set_device(self.dev_var.get()))
                          for i, n in enumerate(self.names)]
        for i, w in enumerate(self.dev_radio):
            w.slot = i
            w.pack(side='left', padx=(2, 12))
        for r, k in enumerate(DEV_KEYS, start=1): self._field(g, r, k)
        self.row_lbl = ttk.Label(g, text='row 0 = vertical average', foreground='gray')
        self.row_lbl.grid(row=4, column=0, columnspan=3, sticky='w', padx=(2, 0))
        self._hint(g, 5, 'click an image : device and ref. channel')

        g = self._lframe(col2, 'Quantity (image & traces)')
        f = ttk.Frame(g)
        f.grid(row=0, column=0, columnspan=3, sticky='w', pady=(0, 4))
        for i, (txt, val) in enumerate(QUANTITY):
            ttk.Radiobutton(f, text=txt, value=val, variable=self.mode,
                            command=self._mode_changed).grid(row=i//2, column=i % 2, sticky='w', padx=(2, 16))
        for r, k in enumerate(('avg', 'envf', None, 'win', 'lag', 'lwin'), start=1):
            if k: self._field(g, r, k)
        self._range_field(g, 3, 'Baseline', width=5, keys=('btau', 'bp'), sep='|')

        g = self._lframe(col2, 'Image')
        ttk.Label(g, text='Interpolation').grid(row=0, column=0, sticky='w', padx=(2, 6))
        f = ttk.Frame(g)
        f.grid(row=0, column=1, columnspan=2, sticky='w')
        for val in ('none', 'linear', 'cubic'):
            ttk.Radiobutton(f, text=val, value=val, variable=self.interp,
                            command=self.update).pack(side='left', padx=(0, 6))
        self._field(g, 1, 'clim')
        self.layout = tk.StringVar(value=args.layout)
        ttk.Label(g, text='Layout').grid(row=2, column=0, sticky='w', padx=(2, 6))
        f = ttk.Frame(g)
        f.grid(row=2, column=1, columnspan=2, sticky='w')
        for val in ('separate', 'combined'):
            ttk.Radiobutton(f, text=val, value=val, variable=self.layout, command=self._layout_changed).pack(side='left', padx=(0, 6))

        g = self._lframe(col2, 'Traces')
        for r, k in enumerate(('ece_cm', 'ecei_cm', 'corr_cm', 'span'), start=2):
            self._field(g, r, k)
        zb = ttk.Frame(g)
        zb.grid(row=6, column=0, columnspan=3, sticky='w', pady=(4, 0))
        ttk.Button(zb, text='Zoom', command=self.zoom_span).pack(side='left')
        ttk.Button(zb, text='Full', command=self.zoom_full).pack(side='left', padx=4)

        self.prof_mode = tk.StringVar(value=args.prof)
        g = self._lframe(col1, 'Te profile')
        for txt, val in (('Te', 'abs'), ('(Te-<Te>)/<Te>', 'rel')):
            ttk.Radiobutton(g, text=txt, value=val, variable=self.prof_mode,
                            command=self.update).pack(side='left', padx=(2, 12))

    def _build_right(self):
        right = ttk.Frame(self.root, padding=6)
        right.pack(side='left', fill='both', expand=True)
        self._build_time_bar(right)
        self.nb = ttk.Notebook(right)
        self.nb.pack(fill='both', expand=True)

        self._build_timeline()
        tab = self.view_tab = ttk.Frame(self.nb)
        self.nb.add(tab, text='Viewer')
        self.fig = Figure(figsize=(12, 8.5))
        # left : four panels with the same time range ; right (from X_RIGHT) : what changes with the selected time
        self.ece_ax = self.fig.add_axes([0.07, 0.375, 0.415, 0.265])
        self.trace_ax = self.fig.add_axes([0.07, 0.055, 0.415, 0.265], sharex=self.ece_ax)
        self.mir_ax = self.fig.add_axes([0.07, 0.85, 0.415, 0.115], sharex=self.ece_ax) # spectrograms
        self.ref_ax = self.fig.add_axes([0.07, 0.69, 0.415, 0.115], sharex=self.ece_ax)
        self.time_axes = (self.ece_ax, self.trace_ax, self.mir_ax, self.ref_ax)
        self.img_axes = [self.fig.add_axes([0.56 + 0.145*i, 0.42, 0.13, 0.49]) for i in range(3)] # placed by _place_images
        self.caxes = [self.fig.add_axes([0.56 + 0.145*i, 0.345, 0.13, 0.01]) for i in range(3)]
        self.comb_ax = self.fig.add_axes([0.56, 0.42, 0.42, 0.49]) # one image of all devices
        self.comb_cax = self.fig.add_axes([0.56, 0.345, 0.42, 0.01])
        self.show_layout(False)
        self.prof_ax = self.fig.add_axes([0.56, 0.055, 0.42, 0.2])
        self.head = self.fig.text(0.77, 0.985, '', ha='center', va='top', fontsize=10)
        self.right_axes = (self.prof_ax, *self.img_axes, *self.caxes, self.comb_ax, self.comb_cax)
        self.canvas = FigureCanvasTkAgg(self.fig, master=tab)
        self.toolbar = ViewerToolbar(self.canvas, tab, pack_toolbar=False)
        self.toolbar.app = self
        self.toolbar.update()
        self.toolbar.pack(side='bottom', fill='x')
        self.canvas.get_tk_widget().pack(fill='both', expand=True)
        self.canvas.mpl_connect('button_press_event', self.on_click)
        self.canvas.mpl_connect('motion_notify_event', self.on_drag)
        self.canvas.mpl_connect('button_release_event', self.on_release)
        self.canvas.mpl_connect('draw_event', self.on_draw)
        self.canvas.mpl_connect('resize_event', lambda e: self.update())
        self.vline = None
        self.back, self.redraw = None, True # picture without the time marks; the upper panels have changed
        self.scrub, self.scrub_job = None, None # time of a drag in the time panels
        self._prof_stat = None
        self.mirnov, self.prof = None, None # (time, data), (time, R, Te)
        self._mir_key, self._ref_key, self.spec_lines = None, None, {}
        self.ece_lines = []
        self._trace_key, self.trace_lines, self.trace_win, self.trace_vline = None, [], None, None

        lf = ttk.Frame(self.nb)
        self.nb.add(lf, text='Log')
        self.log = tk.Text(lf, font='TkFixedFont', wrap='none')
        ys = ttk.Scrollbar(lf, command=self.log.yview)
        self.log.configure(yscrollcommand=ys.set)
        ys.pack(side='right', fill='y')
        self.log.pack(fill='both', expand=True)

    def _build_time_bar(self, parent):
        """Selected time, step and play, below the plots of all tabs."""
        bar = ttk.Frame(parent, padding=(4, 4, 4, 0))
        bar.pack(side='bottom', fill='x')
        def entry(key, width):
            label, unit = FIELDS[key][:2]
            ttk.Label(bar, text=label, font=self.bold).pack(side='left', padx=(0, 4))
            self._entry(bar, key, width).pack(side='left')
            ttk.Label(bar, text=unit, foreground='gray').pack(side='left', padx=(3, 14))
        def button(text, width, cmd):
            b = ttk.Button(bar, text=text, width=width, command=cmd)
            b.pack(side='left', padx=(0, 2))
            return b
        entry('time', 11)
        button('<', 3, lambda: self.move(-1))
        button('>', 3, lambda: self.move(1))
        self.play_btn = button('Play', 6, self.toggle_play)
        ttk.Frame(bar, width=14).pack(side='left')
        entry('step', 8)
        button('/2', 3, lambda: self.set_step(0.5))
        button('x2', 3, lambda: self.set_step(2))
        self.time_lbl = ttk.Label(bar, text='', foreground='gray')
        self.time_lbl.pack(side='left', padx=12)
        tk.Button(bar, text='?', width=1, padx=2, pady=0, font=self.bold,
                  command=lambda: self.show_help('Time')).pack(side='left')

    def _build_timeline(self):
        tab = self.tl_tab = ttk.Frame(self.nb)
        self.nb.add(tab, text='Timeline')
        bar = ttk.Frame(tab, padding=(4, 4))
        bar.pack(side='top', fill='x')
        tk.Button(bar, text='?', width=1, padx=2, pady=0, font=self.bold,
                  command=lambda: self.show_help('Timeline')).pack(side='left')
        self.tl_lbl = ttk.Label(bar, text='', foreground='gray')
        self.tl_lbl.pack(side='left', padx=8)
        self.tl_fig = Figure(figsize=(12, 9))
        self.tl_canvas = FigureCanvasTkAgg(self.tl_fig, master=tab)
        self.tl_toolbar = Toolbar(self.tl_canvas, tab, pack_toolbar=False)
        self.tl_toolbar.update()
        self.tl_toolbar.pack(side='bottom', fill='x')
        self.tl_canvas.get_tk_widget().pack(fill='both', expand=True)
        self.tl_canvas.mpl_connect('button_press_event', self.on_tl_press)
        self.tl_canvas.mpl_connect('motion_notify_event', self.on_tl_motion)
        self.tl_canvas.mpl_connect('button_release_event', self.on_tl_release)
        self.tl_canvas.mpl_connect('draw_event', self.on_tl_draw)
        self.tl_back = None # picture during a drag
        self.tl_range, self.tl_ecei_ax, self.tl_ecei_key, self.tl_ecei_msg = None, None, None, ''
        self.tl_shot, self.tl_axes, self.tl_marks, self.tl_press = None, [], [], None
        self.tl_mir, self.tl_mir_key = None, None # (panel, data of the coils), options of the drawn spectrogram
        self.nb.bind('<<NotebookTabChanged>>', lambda e: (self.draw_tl_ecei(), self.mark_timeline(), self.root.after_idle(self.focus_plot)))

    # ------------------------------------------------------------- channels in use
    def ece_on(self):
        """True for the loaded ECE channels that are in use."""
        off = self.ece_off.get(self.shot, ())
        return np.array([c not in off for c in self.ece[3]], dtype=bool)

    def chosen(self, shot, dev):
        """Channels of a device set by hand : ((name, used), ...)"""
        return tuple(sorted((c, u) for c, u in self.chan_set.get(shot, {}).items() if c[5:-4] == dev))

    def show_channels(self):
        """Window to choose the channels, one tab for each diagnostic."""
        if self.chan_win is None or not self.chan_win.winfo_exists():
            win = self.chan_win = tk.Toplevel(self.root)
            win.bind('<Escape>', lambda e: win.destroy())
            bar = ttk.Frame(win, padding=(10, 4, 10, 10))
            bar.pack(side='bottom', fill='x')
            tk.Button(bar, text='?', width=1, padx=2, pady=0, font=self.bold, command=lambda: self.show_help('Channels')).pack(side='left')
            ttk.Button(bar, text='Close', command=win.destroy).pack(side='right')
            nb = ttk.Notebook(win)
            nb.pack(fill='both', expand=True, padx=6, pady=6)
            self.chan_tabs, self.coil_vars = {}, None
            for name in (0, 1, 2, 'ECE', 'Mirnov'): # number of an ECEI device, or name
                self.chan_tabs[name] = ttk.Frame(nb, padding=10)
                nb.add(self.chan_tabs[name], text=str(name))
            self.chan_nb = nb
            nb.select(self.slot)
        self.fill_channels()
        self.chan_win.lift()

    def fill_channels(self, *names):
        """Contents of the tabs (all without names), if the window is open."""
        if self.chan_win is None or not self.chan_win.winfo_exists(): return
        self.chan_win.title('Channels' + (f': #{self.shot}' if self.shot is not None else ''))
        for i in range(3): self.chan_nb.tab(i, text=f'ECEI {self.names[i]}')
        for name, func in (*((i, lambda tab, i=i: self._ecei_tab(tab, i)) for i in range(3)), ('ECE', self._ece_tab), ('Mirnov', self._mirnov_tab)):
            if names and name not in names: continue
            tab = self.chan_tabs[name]
            for w in tab.winfo_children(): w.destroy()
            func(tab)

    def _chan_text(self, tab, text):
        ttk.Label(tab, text=text, foreground='gray', justify='left').pack(anchor='w', pady=(0, 8))

    def _ecei_tab(self, tab, slot):
        """Check boxes at the positions of the array, as in the image."""
        b = self.datas.get(slot)
        if b is None: self._chan_text(tab, f'no data of {self.names[slot]} loaded'); return
        self._chan_text(tab, 'Unchecked channels are not used : filled from the neighbors in the image, gray in the traces, left out of the averages.\n'
                             'Number : signal level [mV] in the ECEI time range ; gray : low signal or saturated, unchecked automatically.\n'
                             'Orange : many spikes, probably a bad channel. Click a row or column title to switch all of it.')
        grid = ttk.Frame(tab)
        grid.pack(anchor='w')
        # b.dead can be older than the choice : a box switched during a load is applied after it
        boxes = self.ecei_vars[slot] = [tk.BooleanVar(value=not d) for d in not_used(b.auto_dead, b.clist, self.chosen(self.shot, b.arr.dev))]
        index = np.arange(len(b.clist)).reshape(b.nrow, b.ncol)
        rows, cols = np.argsort(-b.z.mean(axis=1)), np.argsort(b.R.mean(axis=0)) # top to bottom, left to right
        def title(text, ks, **pos):
            lb = ttk.Label(grid, text=text, font=self.bold, cursor='hand2')
            lb.grid(**pos, padx=3)
            lb.bind('<Button-1>', lambda e: self.switch_ecei(slot, ks))
        for x, j in enumerate(cols, start=1): title(f'xx{j + 1:02d}', index[:, j], row=0, column=x)
        for y, r in enumerate(rows, start=1):
            title(f'{r + 1:02d}xx', index[r], row=y, column=0)
            for x, j in enumerate(cols, start=1):
                k = index[r, j]
                color = 'gray' if b.auto_dead[k] else '#c05000' if b.noisy[k] else 'black'
                tk.Checkbutton(grid, text=f'{b.siglev[k]*1e3:.0f}', variable=boxes[k], fg=color, activeforeground=color, pady=0, bd=0,
                               command=lambda: self.apply_ecei(slot)).grid(row=y, column=x, sticky='w', padx=2)
        bar = ttk.Frame(tab)
        bar.pack(anchor='w', pady=(8, 0))
        for text, used in (('All', lambda: [True]*len(b.clist)), ('None', lambda: [False]*len(b.clist)),
                           ('Without orange', lambda: [v.get() and not n for v, n in zip(boxes, b.noisy)])):
            ttk.Button(bar, text=text, command=lambda f=used: self.set_ecei(slot, f())).pack(side='left', padx=(0, 4))
        ttk.Button(bar, text='Automatic', command=lambda: self.auto_ecei(slot)).pack(side='left')

    def switch_ecei(self, slot, ks):
        """A row or column : off if all its channels with a signal are on, else these on."""
        used = [v.get() for v in self.ecei_vars[slot]]
        ks = [k for k in ks if not self.datas[slot].auto_dead[k]]
        new = not all(used[k] for k in ks)
        for k in ks: used[k] = new
        self.set_ecei(slot, used)

    def set_ecei(self, slot, used):
        for v, u in zip(self.ecei_vars[slot], used): v.set(bool(u))
        self.apply_ecei(slot)

    def auto_ecei(self, slot):
        """Forget the choice of this device and shot."""
        chosen = self.chan_set.get(self.shot, {})
        for c in self.datas[slot].clist: chosen.pop(c, None)
        self.set_ecei(slot, ~self.datas[slot].auto_dead)

    def apply_ecei(self, slot):
        """Take the check boxes of a device into use. Only boxes that were switched change the choice : a channel without signal
        in this time range keeps the choice made in another one."""
        b, chosen = self.datas[slot], self.chan_set.setdefault(self.shot, {})
        for c, v, d, off in zip(b.clist, self.ecei_vars[slot], b.auto_dead, not_used(b.auto_dead, b.clist, chosen.items())):
            if v.get() != off: continue # not switched
            if v.get() == (not d): chosen.pop(c, None) # as the automatic choice
            else: chosen[c] = v.get()
        b.arr.select(self.chosen(self.shot, b.arr.dev)) # neighbor for the cross power
        self.process()

    def _ece_tab(self, tab):
        if self.ece is None: self._chan_text(tab, 'no ECE data loaded'); return
        self._chan_text(tab, 'Unchecked channels are not used in the ECE traces and the Te profile.\n<Te> : average over the ECE time range')
        grid = ttk.Frame(tab)
        grid.pack(anchor='w')
        self.ece_vars = {}
        for i, (c, R, Te, on) in enumerate(zip(self.ece[3], self.ece[1], self.prof[2].mean(axis=1), self.ece_on())):
            var = self.ece_vars[c] = tk.BooleanVar(value=bool(on))
            ttk.Checkbutton(grid, text=f'{c}   R {R:.1f} cm   <Te> {Te:.3f} keV', variable=var,
                            command=self.apply_ece).grid(row=i % 14, column=i//14, sticky='w', padx=(0, 16))
        bar = ttk.Frame(tab)
        bar.pack(anchor='w', pady=(8, 0))
        for text, value in (('All', True), ('None', False)):
            ttk.Button(bar, text=text, command=lambda v=value: self.set_ece(v)).pack(side='left', padx=(0, 4))

    def set_ece(self, value):
        for v in self.ece_vars.values(): v.set(value)
        self.apply_ece()

    def apply_ece(self):
        """Take the ECE check boxes into use. Channels outside the loaded R range keep their state."""
        off = self.ece_off.setdefault(self.shot, set())
        for c, v in self.ece_vars.items():
            if v.get(): off.discard(c)
            else: off.add(c)
        self._prof_stat = None # vertical axis of the profile again
        self.scale_ece()
        self.show_info()
        self.update()

    def _mirnov_tab(self, tab):
        """Two coils : radio buttons, applied together (they are read again)."""
        self._chan_text(tab, 'Coil 1 : its power, or the cross power with coil 2. Number : signal of 2-200 kHz [mV] in 10 ms at the middle of the\n'
                             'ECE time range ; gray : no data, orange : much weaker or stronger than the other coils of the array.')
        level = self.coil_level.get(self.shot)
        if self.coil_vars is None: self.coil_vars = [tk.StringVar(value=c) for c in self.coils] # else : a choice not applied yet stays
        grid = ttk.Frame(tab)
        grid.pack(anchor='w')
        for a, (kind, name) in enumerate((('MC1T', 'toroidal'), ('MC1P', 'poloidal'))):
            coils = [c for c in kio.MIRNOV_ANGLE if c.startswith(kind)]
            good = [level[c] for c in coils if level and level[c]]
            mid = np.median(good) if good else np.nan
            for half in range(2): # 11 coils in a column
                col = 5*(2*a + half)
                for j, text in enumerate((f'{name}', '1', '2')):
                    ttk.Label(grid, text=text, font=self.bold).grid(row=0, column=col + j, sticky='w' if j == 0 else '')
                for r, c in enumerate(coils[11*half:11*(half + 1)], start=1):
                    v = level[c] if level else None
                    color = 'black' if not level else 'gray' if v is None else 'black' if mid/3 < v < 3*mid else '#c05000'
                    ttk.Label(grid, text=f'{c}  {kio.MIRNOV_ANGLE[c]:.0f} deg', foreground=color).grid(row=r, column=col, sticky='w', padx=(0, 6))
                    for j, var in enumerate(self.coil_vars): ttk.Radiobutton(grid, value=c, variable=var).grid(row=r, column=col + 1 + j)
                    ttk.Label(grid, text='-' if v is None else f'{v:.1f}', foreground=color).grid(row=r, column=col + 3, sticky='e', padx=(4, 18))
        bar = ttk.Frame(tab)
        bar.pack(anchor='w', pady=(8, 0))
        ttk.Button(bar, text='Apply', command=self.apply_coils).pack(side='left')
        ttk.Label(bar, text=f'in use : {self.coils[0]}, {self.coils[1]}', foreground='gray').pack(side='left', padx=10)
        if level is None and self.shot is not None:
            self.want_level = True
            if not self.busy: self.read_level()

    def read_level(self):
        """Signal of all coils, once for each shot."""
        self.want_level = False
        shot = self.shot
        if shot is None or shot in self.coil_level: return
        t = float(np.mean(self.etrange))
        def job():
            try:
                self.jobs.put(('coil_level', shot, kio.mirnov_level(shot, (t - 5e-3, t + 5e-3)), None))
            except Exception as e:
                self.jobs.put(('coil_level', shot, {}, str(e)))
        self._start('Reading the signal level of the Mirnov coils ...', job)

    def apply_coils(self):
        coils = tuple(v.get() for v in self.coil_vars)
        if coils[0] == coils[1]:
            self.set_status('Mirnov : choose two different coils (one coil : "one coil" of Spectrograms)', 'error'); return
        if coils == self.coil_job or (self.coil_job is None and coils == self.coils and self.mir_all is not None):
            if self.want_coils is not None: # the last choice counts
                self.want_coils = None
                self.set_status(f'Mirnov coils: {coils[0]}, {coils[1]}')
            return
        self.want_coils = coils
        if self.busy: self.set_status(f'{coils[0]}, {coils[1]} will be read after the current job')
        else: self.read_coils()

    def read_coils(self):
        """Data of other Mirnov coils, for both tabs."""
        coils, self.want_coils = self.want_coils, None
        shot, plasma = self.tl_shot, self.tl_range
        etrange = self.etrange if self.shot == shot else None # None : only the Timeline, ECEI not loaded
        if shot is None: # used by the next Load
            self.coils = coils
            self.fill_channels('Mirnov'); return
        def job():
            try:
                whole = kio.mirnov_data(shot, plasma, MIRNOV_PAD, coils)
                part = kio.mirnov_data(shot, etrange, MIRNOV_PAD, coils, whole) if etrange is not None else None
                self.jobs.put(('coils', shot, coils, whole, part))
            except Exception as e:
                self.jobs.put(('error', f'Mirnov coils not changed: {e}'))
        self.coil_job = coils
        self._start(f'Reading {coils[0]}, {coils[1]} ...', job)

    def show_help(self, group):
        """Help page of a group; one window, its text is replaced."""
        if self.help_win is None or not self.help_win.winfo_exists():
            win = self.help_win = tk.Toplevel(self.root)
            self.help_txt = tk.Text(win, wrap='word', font='TkFixedFont', width=90, height=34, padx=10, pady=8)
            sb = ttk.Scrollbar(win, command=self.help_txt.yview)
            self.help_txt.configure(yscrollcommand=sb.set)
            sb.pack(side='right', fill='y')
            self.help_txt.pack(fill='both', expand=True)
            win.bind('<Escape>', lambda e: win.destroy())
        self.help_win.title(f'Help: {group}')
        self.help_txt.configure(state='normal')
        self.help_txt.delete('1.0', 'end')
        self.help_txt.insert('1.0', HELP[group])
        self.help_txt.configure(state='disabled')
        self.help_win.lift()

    # ------------------------------------------------------------- fields
    def _mark(self, key):
        ent = self.ents.get(key)
        if ent is None or str(ent.cget('state')) == 'disabled': return
        try:
            v = parse(FIELDS[key][2], self.vars[key].get())
        except ValueError:
            ent.configure(bg=BAD); return
        ent.configure(bg='white' if v == self.applied.get(key) else CHANGED)

    def value(self, key):
        return self.applied[key]

    def reject(self, msg, *keys):
        """A field that cannot be used : red, with the reason in the status bar."""
        for k in keys: self.ents[k].configure(bg=BAD)
        self.set_status(msg, 'error')

    def check(self, key, v):
        """Reason why the value cannot be used, or None."""
        name = FIELDS[key][0]
        if key in ('ref', 'cmp') and v is not None and not valid_channel(v):
            return f'{name}: row 01-{NROW} and column 01-{NCOL:02d}, e.g. 1204'
        if key == 'row' and not (0 <= v <= NROW):
            return f'{name}: enter a row 1-{NROW}, or 0 for the vertical average'
        if key == 'thres' and not (0 <= v < 1): return f'{name} must be 0 or more, and below 1 (0 : none)'
        if key in ('cavg', 'envf', 'btau') and v < 0: return f'{name} must be >= 0 (0 : none)'
        if key == 'bp' and not (0 < v < 0.5): return f'{name} must be above 0 and below 0.5'
        if key in ('avg', 'win', 'lwin', 'span', 'ece_cm', 'ecei_cm', 'corr_cm', 'sfmax', 'sdf', 'step', 'clim') and v is not None and v <= 0:
            return f'{name} must be > 0'
        if key == 'time' and v is not None:
            if self.ecei is None: return 'no ECEI data loaded'
            t = self.ecei.time
            if not (t[0] - 1e-6 <= v <= t[-1] + 1e-6): return f'time must be in the ECEI time range {t[0]:g}-{t[-1]:g} s'

    def apply(self, key):
        """Apply a field (Enter or focus out); no action when the value is in use already."""
        try:
            v = parse(FIELDS[key][2], self.vars[key].get())
        except ValueError:
            self.reject(f'{FIELDS[key][0]}: cannot read "{self.vars[key].get()}"', key); return
        if v == self.applied[key]: return
        if key in ('fL', 'fH'):
            self.apply_filter(); return
        if key in ('pL', 'pH'):
            self.apply_color_range(); return
        why = self.check(key, v)
        if why:
            self.reject(why, key); return
        if key == 'time': # blank : back to the selected time
            if v is None: self.revert(key)
            else: self.applied[key] = v; self._mark(key); self.select(self.ecei.index(v))
            return
        self.applied[key] = v
        self._mark(key)
        if key in ('ref', 'cmp') and v is not None and self.arr is not None and self.arr.dead[self.arr.channel_index(v)]:
            self.set_status(f'{self.arr.clist[self.arr.channel_index(v)]} is not in use (Channels... of Data)', 'warn')
        if key == 'step': self.set_step(1, v)
        elif key == 'span': self.zoom_span()
        elif key == 'ece_cm': self.scale_ece()
        elif key in ('envf', 'btau', 'bp', 'lwin'): self.process()
        else:
            if key == 'cavg': self._mode_state() # Threshold is used or not
            self.update()

    def data_options(self, dev, shot=None):
        """What EceiData.process needs for a device besides the band."""
        return self.env_opt(), self.despike.get(), self.chosen(shot or self.shot, dev)

    def env_opt(self):
        """Low pass [kHz], baseline time [ms] and p of the envelope, window of the radial correlation length [ms]."""
        return tuple(self.applied[k] for k in ('envf', 'btau', 'bp', 'lwin'))

    def frange(self):
        return [self.applied['fL'], self.applied['fH']]

    def _mark_filter(self):
        self._mark('fL'); self._mark('fH')

    def read_filter(self):
        """[low cut, high cut] from the two fields; None (fields marked) if they cannot be used."""
        fr = []
        for k in ('fL', 'fH'):
            try:
                v = parse('float', self.vars[k].get())
                if v < 0: raise ValueError
            except ValueError:
                self.reject(f'{FIELDS[k][0]}: enter a frequency >= 0 [kHz]', k); return None
            fr.append(v)
        if fr[0] > 0 and fr[1] > 0 and fr[0] >= fr[1]:
            self.reject('Low cut must be below High cut', 'fL', 'fH'); return None
        return fr

    def apply_filter(self):
        fr = self.read_filter()
        if fr is not None and fr != self.frange(): self.process(fr)

    def color_range(self):
        """Percentiles of the colour limits of the spectrograms."""
        return (self.applied['pL'], self.applied['pH'])

    def apply_color_range(self):
        """The two fields are used together, so that both can be moved past the values in use."""
        keys, pct = ('pL', 'pH'), []
        for k in keys:
            try:
                v = parse('float', self.vars[k].get())
                if not 0 <= v <= 100: raise ValueError
            except ValueError:
                self.reject(f'{FIELDS[k][0]}: enter a percentile 0-100', k); return
            pct.append(v)
        if tuple(pct) == self.color_range(): return
        if pct[0] >= pct[1]:
            self.reject('Color range: low must be below high', *keys); return
        self.applied['pL'], self.applied['pH'] = pct
        for k in keys: self._mark(k)
        self.set_status(f'Color range of the spectrograms: {pct[0]:g} - {pct[1]:g} %')
        self.update()

    def _set_field(self, key, text, applied=True):
        """Put a text in a field; applied : it is the value in use."""
        if applied:
            self.applied[key] = parse(FIELDS[key][2], text)
        self.vars[key].set(text)
        self._mark(key)

    def _mode_changed(self):
        self._mode_state()
        self.update()

    def _mode_state(self):
        """Fields that the quantity or the spectrogram does not use are disabled."""
        mode = self.mode.get()
        corr, length = mode == 'corr', mode == 'length'
        cross, mir = self.spec_mode.get() == 'cross', self.mir_mode.get() == 'cross'
        for k, on in (('avg', not (corr or length)), ('envf', mode in ('env', 'length')), ('btau', mode == 'env'),
                      ('bp', mode == 'env'), ('lwin', length), ('win', corr), ('lag', corr),
                      ('ecei_cm', not (corr or length)), ('corr_cm', corr or length), ('cmp', cross), ('cavg', cross or mir),
                      ('thres', (cross or mir) and self.applied['cavg'] == 0),
                      *((k, not (cross and mir) or self.applied['cavg'] > 0) for k in ('pL', 'pH'))):
            self.ents[k].configure(state='normal' if on else 'disabled')
            if on: self._mark(k)

    def reset(self):
        """Data fields back to the values of the last Load."""
        for k in DATA_KEYS:
            self.vars[k].set(self.field_text(k))
        if self.datas:
            for i, v in enumerate(self.dev_on): v.set(i in self.datas)
        self.set_status('Data fields reset to the loaded values')

    # ------------------------------------------------------------- jobs
    def set_status(self, msg, level='info'):
        self.status.configure(text=msg, foreground={'info': 'black', 'warn': '#b35900', 'error': '#c00000'}[level])
        self.log.insert('end', {'info': '', 'warn': '[Warning] ', 'error': '[Error] '}[level] + msg + '\n')
        self.log.see('end')

    def on_error(self, *exc):
        """Error in a callback : also in the window, not only in the terminal."""
        self.set_status(f'{exc[0].__name__}: {exc[1]} (details in the Log tab)', 'error')
        self.log.insert('end', ''.join(traceback.format_exception(*exc)) + '\n')
        self.log.see('end')

    def _start(self, msg, target):
        """Run a job in a thread; it sends its result to _handle. Not to be called while another one runs."""
        self.busy = True
        self.prog.start(12)
        self.set_status(msg)
        threading.Thread(target=target, daemon=True).start()

    def _poll(self):
        try:
            while True:
                try:
                    item = self.jobs.get_nowait()
                except queue.Empty:
                    break
                if item[0] not in ('timeline', 'arrays'): # sent in the middle of a load
                    self.busy, self.loading, self.coil_job = False, None, None
                    self.prog.stop()
                try:
                    try:
                        self._handle(*item)
                    finally:
                        if not self.busy: self._next()
                except Exception:
                    self.on_error(*sys.exc_info())
        finally:
            self.root.after(100, self._poll)

    def _next(self):
        """Work that was asked for during the last job."""
        if self.load_pending is not None:
            (vals, to_viewer), self.load_pending = self.load_pending, None
            self.load(vals, to_viewer); return
        if self.filter_pending:
            self.filter_pending = False
            fr = self.read_filter()
            self.process(fr if fr is not None else self.frange())
        if self.want_coils is not None and not self.busy: self.read_coils()
        if self.want_level and not self.busy: self.read_level()
        self.check_spec()

    def load(self, vals=None, to_viewer=False):
        """Read the data; vals : values of the Data fields (None : from the fields), to_viewer : open the Viewer tab then."""
        if vals is None:
            vals = {}
            for k in DATA_KEYS:
                try:
                    vals[k] = parse(FIELDS[k][2], self.vars[k].get())
                except ValueError:
                    self.reject(f'{FIELDS[k][0]}: cannot read "{self.vars[k].get()}"', k); return
            for label, (k0, k1) in RANGES.items():
                if not vals[k0] < vals[k1]:
                    self.reject(f'{label}: the second value must be larger than the first', k0, k1); return
            vals['devs'] = tuple(i for i, v in enumerate(self.dev_on) if v.get())
            if not vals['devs']: self.set_status('Devices: choose at least one', 'error'); return
        if self.busy: # after the current job
            if vals == self.loading and not to_viewer: # e.g. a double click on Load
                if self.load_pending is not None: # the last request counts
                    self.load_pending = None
                    self.set_status(f'Loading {vals["shot"]} ...')
                return
            self.load_pending = (vals, to_viewer)
            self.set_status(f'#{vals["shot"]} {vals["t0"]:g}-{vals["t1"]:g} s will be loaded after the current job'); return
        self.loading = vals
        frange, shot, coils, names = self.read_filter() or self.frange(), vals['shot'], self.coils, ke.devices(vals['shot'])
        options = {i: self.data_options(names[i], shot) for i in vals['devs']}
        trange, etrange, Rrange = ([vals[k0], vals[k1]] for k0, k1 in RANGES.values())
        if self.playing: self.toggle_play()
        new_shot = shot != self.tl_shot or (self.tl_failed and not self.arrs) # no connection last time : all again
        arrs0 = dict(self.arrs) if not new_shot else {}
        have = self.mir_all if not new_shot else None # Mirnov data of the whole plasma
        plasma = self.tl_range

        def job():
            buf = io.StringIO()
            arrs, datas, errs, f_err = {}, {}, [], []
            def read(): # a device without data does not stop the others
                for i in vals['devs']:
                    try:
                        arrs[i] = arrs0.get(i) or EceiArray(ke.EceiShot(shot, names[i]), i)
                        b = EceiData(arrs[i], trange, args.norm)
                        try:
                            b.use(b.process(frange, *options[i]))
                        except ValueError as e:
                            f_err.append(str(e))
                            b.use(b.process([0, 0], *options[i]))
                        datas[i] = b
                    except Exception as e:
                        errs.append(f'{names[i]}: {e}')
            try:
                with contextlib.redirect_stdout(buf), ThreadPoolExecutor(1) as pool:
                    reading = pool.submit(read) # during the timeline
                    rng, have1 = plasma, have
                    if new_shot: # shown also when the ECEI data cannot be read
                        d = kio.timeline_data(shot, args.efit, MIRNOV_PAD, coils)
                        self.jobs.put(('timeline', shot, d))
                        rng, have1 = d['range'], d.get('mirnov')
                    reading.result()
                    self.jobs.put(('arrays', shot, dict(arrs), rng, '; '.join(errs)))
                    if not datas: raise ValueError('; '.join(errs))
                    ece, ece_err, prof = None, None, None
                    try:
                        t, R, Te, ch = kio.ece_data(shot, etrange, Rrange)
                        ece, prof = (t, R, normalized(Te), ch), (t, R, Te)
                    except Exception as e:
                        ece_err = str(e)
                    more, more_err = [None, prof], errs
                    try:
                        more[0] = kio.mirnov_data(shot, etrange, MIRNOV_PAD, coils, have1)
                    except Exception as e:
                        more_err.append(f'Mirnov: {e}')
                self.jobs.put(('loaded', vals, ece, datas, ece_err, f_err[0] if f_err else None, buf.getvalue(), more, more_err, to_viewer))
            except Exception as e:
                self.jobs.put(('error', f'ECEI load failed: {e}', buf.getvalue()))
        warn = f' (long ECEI time range {trange[1] - trange[0]:g} s needs large memory)' if trange[1] - trange[0] > DRAG_MAX else ''
        self._start(f'Loading {shot} ...{warn}', job)

    def process(self, frange=None):
        """Filter and envelope of the fields, in a thread; frange : new band, None : the one in use."""
        frange = list(frange or self.frange())
        if self.busy: # e.g. Tab from Low cut to High cut while the first filter runs
            self.filter_pending = True
            self.set_status('the filter will be applied after the current job'); return
        if not self.datas:
            self.applied['fL'], self.applied['fH'] = frange; self._mark_filter(); return
        todo = [(b, opt) for b in self.datas.values() for opt in [self.data_options(b.arr.dev)] if (b.frange, b.options) != (frange, opt)]
        if not todo: return
        def job():
            try:
                self.jobs.put(('filtered', [(b, b.process(frange, *opt)) for b, opt in todo]))
            except Exception as e:
                self.jobs.put(('error', f'Filter failed: {e}'))
        self._start(f'Filtering {frange[0]:g}-{frange[1]:g} kHz ...', job)

    def check_spec(self):
        """Read the channels of the spectrogram that are not in memory (another reference or comparison channel)."""
        s = self.spec
        if s is None or self.busy: return
        need = [k for k in dict.fromkeys(self.pair(s.arr)) if k is not None and k not in s.y and k not in s.failed]
        if not need: return
        def job():
            out, failed = [], {}
            with contextlib.redirect_stdout(io.StringIO()):
                for k in need:
                    try:
                        out.append(s.read(k))
                    except Exception as e:
                        failed[k] = str(e)
            self.jobs.put(('spec_read', s, out, failed))
        self._start('Reading ' + ', '.join(s.arr.clist[k] for k in need) + ' for the spectrogram ...', job)

    def clear_viewer(self, shot):
        """Remove the plots of the previous shot, until the ECEI data of the new one are loaded."""
        if self.playing: self.toggle_play()
        self.datas, self.ece, self.mirnov, self.prof, self.shot = {}, None, None, None, None
        self.trace_lines, self.ece_lines, self.spec_lines = [], [], {}
        self.vline = self.trace_win = self.trace_vline = None
        self.applied['time'] = None; self.vars['time'].set('')
        for ax in (*self.time_axes, *self.right_axes): ax.clear()
        self.head.set_text('')
        self.ece_ax.set_title(f'#{shot} : no ECEI data loaded', fontsize=10)
        self.info.configure(text=f'#{shot}: no ECEI data loaded', foreground='gray')
        self.spike_btn.configure(text='Remove single-channel spikes')
        self.time_lbl.configure(text='')
        self.toolbar.update() # no views of the previous shot
        self.fill_channels()
        self.draw_all()

    def pair(self, arr):
        """Indices of the reference and the comparison channel of a device."""
        return arr.pair(self.channel(arr.slot, 'ref'), self.channel(arr.slot, 'cmp'), self.spec_mode.get() == 'cross')

    def _handle(self, kind, *data):
        if kind == 'timeline':
            self.arrs, self.specs, self.tl_ecei_msg = {}, {}, 'reading ECEI ...'
            self.set_names(data[0])
            if data[0] != self.shot: self.clear_viewer(data[0])
            self.mir_all, self.tl_failed = data[1].get('mirnov'), 'error' in data[1]
            self.plot_timeline(*data)
            if 'error' in data[1]: self.set_status(data[1]['error'], 'error')
            return
        if kind == 'arrays': # the channels of the spectrogram are read by check_spec after the load
            shot, arrs, rng, self.tl_ecei_msg = data
            for i, arr in arrs.items():
                if self.arrs.get(i) is arr: continue
                self.arrs[i], self.specs[i] = arr, SpecData(arr, rng, args.norm)
                arr.select(self.chosen(shot, arr.dev))
                if arr.approx_pos: self.set_status(f'{arr.dev}: no operation parameters of this shot : approximate positions used', 'warn')
            self.draw_tl_ecei(); return
        if kind == 'spec_read':
            s, out, failed = data
            for d in out: s.add(*d)
            s.failed |= set(failed)
            keep = self.pair(s.arr) # only the channels in use stay in memory
            for k in [k for k in s.y if k not in keep]: del s.y[k], s.bad[k]
            if failed: self.set_status('; '.join(f'{s.arr.clist[k]}: {e}' for k, e in failed.items()), 'error')
            else: self.set_status('ECEI spectrogram channels: ' + ', '.join(s.arr.clist[k] for k in s.y))
            self.update()
            return
        if kind == 'loaded':
            vals, ece, datas, ece_err, f_err, text, more, more_err, to_viewer = data
            if text: self.log.insert('end', text)
            self.ece, self.datas = ece, datas
            self.mirnov, self.prof = more
            self._mir_key = self._ref_key = self._prof_stat = None
            for sp in self.specs.values(): sp.failed.clear() # try again
            self.trace_lines = [] # of the previous data : not to be filled again when the ECE panel is cleared
            for k in DATA_KEYS:
                self.applied[k] = vals[k]; self._mark(k)
            self.shot, self.etrange, self.Rrange = vals['shot'], [vals['et0'], vals['et1']], [vals['R0'], vals['R1']]
            for b in datas.values(): b.arr.select(self.chosen(self.shot, b.arr.dev), b.auto_dead)
            if self.slot not in datas: self.set_device(next(iter(datas))) # the active device has no data
            b = self.ecei
            self.applied['fL'], self.applied['fH'] = b.frange
            self._mark_filter()
            t = self.applied['time'] # stays if it is in the new range
            self.idx = b.index(t) if t is not None and b.time[0] <= t <= b.time[-1] else len(b.time)//2
            self.step = self.step_samples(self.applied['step'])
            self.show_info()
            notes = [n for n in (f'ECE: {ece_err}' if ece_err else '', f'filter: {f_err}' if f_err else '', *more_err) if n]
            notes += [f'{d.arr.dev}: no signal' for d in datas.values() if d.auto_dead.all()]
            self.set_status(f'loaded #{self.shot}' + (' (' + '; '.join(notes) + ')' if notes else ''), 'warn' if notes else 'info')
            self.root.title(f'KSTAR ECEI GUI - #{self.shot}')
            self.plot_ece()
            self.fill_channels()
            self._trace_key = None # new data : trace lines again
            self.toolbar.update() # Home and Back : views of the new data only
            self.update()
            if to_viewer: self.nb.select(self.view_tab)
            self.check_layout()
            if any(d.options != self.data_options(d.arr.dev) for d in datas.values()): self.filter_pending = True # changed during the load
        elif kind == 'filtered':
            done = [(b, out) for b, out in data[0] if self.datas.get(b.arr.slot) is b]
            if not done: return
            for b, out in done: b.use(out)
            self.applied['fL'], self.applied['fH'] = done[0][0].frange
            self._mark_filter()
            num = sum(b.num_spikes for b in self.datas.values())
            self.set_status(f'filter {self.ftext()} applied' + (f', {num} spikes removed' if self.ecei.options[1] and num else ''))
            self.show_info()
            self.update()
        elif kind == 'coils':
            shot, coils, whole, part = data
            if shot != self.tl_shot: return
            self.coils, self.mir_all, self.mirnov = coils, whole, part
            self.tl_mir, self.tl_mir_key = (self.tl_axes[[p[1] for p in TL_PANELS].index('mirnov')], whole), None
            self.set_status(f'Mirnov coils: {coils[0]}, {coils[1]}' + ('' if whole[2] is not None else f' (no {coils[1]} data)'),
                            'info' if whole[2] is not None else 'warn')
            self.fill_channels('Mirnov')
            self.update()
        elif kind == 'coil_level':
            shot, level, err = data
            if err: self.set_status(f'Mirnov coils: {err}', 'error'); return # read again when the window is opened again
            self.coil_level[shot] = level
            self.set_status('Mirnov coils: signal levels read')
            if shot == self.shot: self.fill_channels('Mirnov')
        elif kind == 'error':
            self.set_status(data[0], 'error')
            if len(data) > 1 and data[1]: self.log.insert('end', data[1])

    def show_info(self):
        """Text below the buttons of Data : loaded devices and channels."""
        b = self.ecei
        text = [f'#{self.shot}: {b.time[0]:.4f}-{b.time[-1]:.4f} s, fs {b.fs/1e3:g} kHz']
        for d in self.datas.values():
            noisy = int(np.sum(d.noisy & ~d.dead))
            text.append(f'{d.arr.dev}: {np.sum(~d.dead)} of {len(d.clist)} ch, R {d.R.min():.0f}-{d.R.max():.0f} cm ({d.arr.src.source})'
                        + (f', {noisy} ch with many spikes' if noisy else '') + (', approximate positions' if d.approx_pos else ''))
        text.append(f'ECE: {self.ece_on().sum()} of {len(self.ece[3])} ch in R {self.Rrange[0]:g}-{self.Rrange[1]:g} m' if self.ece is not None else 'no ECE')
        self.info.configure(text='\n'.join(text), foreground='black')
        self.spike_btn.configure(text=f'Remove single-channel spikes ({sum(d.num_spikes for d in self.datas.values())} found)')

    def quit(self):
        self.playing = False
        self.root.quit() # the process ends after mainloop(); destroy() here would send resize events to widgets already destroyed (X11)

    # ------------------------------------------------------------- plots
    def ftext(self):
        fL, fH = self.ecei.frange
        if fH >= self.ecei.fs/2e3: fH = 0
        if fL == 0 and fH == 0: return 'none'
        if fL == 0: return f'< {fH:g} kHz'
        if fH == 0: return f'> {fL:g} kHz'
        return f'{fL:g}-{fH:g} kHz'

    def plot_timeline(self, shot, d):
        fig = self.tl_fig
        fig.clear()
        self.tl_shot, self.tl_marks, self.tl_range, self.tl_ecei_key = shot, [], d['range'], None
        self.tl_mir_key = None
        self.tl_axes = list(fig.subplots(len(TL_PANELS), 1, sharex=True, gridspec_kw=dict(
            hspace=0.07, height_ratios=[p[0] for p in TL_PANELS], left=0.07, right=0.93, top=0.96, bottom=0.055)))
        t0, t1 = d['range']
        for ax, (_, left, right) in zip(self.tl_axes, TL_PANELS):
            handles = []
            if left == 'ecei': # drawn by draw_tl_ecei
                self.tl_ecei_ax = ax; continue
            if left == 'mirnov':
                self.tl_mir = (ax, d['mirnov']) if 'mirnov' in d else None # drawn by draw_tl_mirnov
                ax.set_ylabel('Mirnov [kHz]', fontsize=9)
            elif left == 'te':
                for (label, t, y), color in zip(d['te'], ('k', 'tab:blue', 'tab:cyan')):
                    handles += ax.plot(t, y, color=color, lw=0.7, label=label)
                if d['te']:
                    ok = [y[(t >= t0)*(t <= t1)] for _, t, y in d['te']]
                    high = [np.percentile(y[np.isfinite(y)], 99.9) for y in ok if np.isfinite(y).any()]
                    if high and max(high) > 0: ax.set_ylim(0, 1.35*max(high))
                ax.set_ylabel('ECE Te [keV]', fontsize=9)
            else:
                for a, side in ((ax, left), (ax.twinx() if right is not None else None, right)):
                    if side is None: continue
                    label, ylim, items = side
                    low, high = [], []
                    for key, name, color, ls in items:
                        if key not in d: continue
                        t, y = d[key]
                        handles += a.plot(t, y, color=color, ls=ls, lw=0.4 if key == 'da' else 1, label=name)
                        if key == 'da': a.yaxis.get_offset_text().set_visible(False) # arbitrary unit
                        y = y[(t >= t0)*(t <= t1)*np.isfinite(y)]
                        if len(y): low.append(np.percentile(y, 0.1)); high.append(np.percentile(y, 99.9))
                    a.set_ylabel(label, fontsize=8, color=items[0][2] if a is not ax else 'k')
                    if ylim is not None and ylim[1] is not None:
                        a.set_ylim(*ylim)
                    elif high: # without single spikes, and room for the legend
                        lo = ylim[0] if ylim is not None else min(low)
                        span = max(max(high) - lo, 1e-6)
                        if ylim is None: lo, span = min(lo, -0.5), max(max(high), 0.5) - min(lo, -0.5) # RMP coils off : only noise
                        a.set_ylim(lo - (0 if ylim is not None else 0.1*span), lo + 1.3*span)
            if handles:
                ax.legend(handles=handles, fontsize=7, loc='upper left', ncol=len(handles), frameon=True, framealpha=0.7, borderpad=0.2)
            elif left != 'mirnov' or 'mirnov' not in d:
                ax.text(0.5, 0.5, 'no data', transform=ax.transAxes, ha='center', va='center', color='gray')
            for a in fig.axes: a.tick_params(labelsize=8)
        self.tl_axes[0].set_title(f'KSTAR #{shot}', fontsize=11)
        self.tl_axes[-1].set_xlabel('Time [s]')
        self.tl_axes[-1].set_xlim(t0, t1)
        self.tl_lbl.configure(text='drag : load that time range in the Viewer     click : select the time'
                              + ('     (no data of this shot on the server)' if set(d['missing']) >= {k for _, *sides in TL_PANELS for s in sides if isinstance(s, tuple) for k, *_ in s[2]} else
                                 f'     (no data : {", ".join(d["missing"])})' if d['missing'] else ''))
        self.draw_tl_ecei()
        self.tl_toolbar.update() # new axes : home view again
        self.mark_timeline()
        self.tl_canvas.draw_idle()

    def spec_options(self, arr):
        """Reference and comparison channel index, average [ms], threshold (None : not used), title of the ECEI spectrogram."""
        k, k2 = self.pair(arr)
        avg = self.value('cavg') if k2 is not None else 0
        thres = self.value('thres') if k2 is not None and avg == 0 else None # as xspec() of fluctana
        label = lambda j: arr.clist[j][5:] + (' (not used)' if arr.dead[j] else '')
        title = ('' if k is None else f'ECEI {label(k)} (ref.) power' if k2 is None else
                 f'ECEI {label(k)} x {label(k2)} cross power, ' + (f'threshold {thres:g}' if thres is not None else f'avg {avg:g} ms'))
        return k, k2, avg, thres, title

    def ecei_spectrogram(self, s, trange, **opt):
        """Result of SpecData.spectrogram with the values of the fields; ValueError with the reason if there is none."""
        k, k2, avg, thres, _ = self.spec_options(s.arr)
        for j in (k, k2):
            if j in s.failed: raise ValueError(f'cannot read {s.arr.clist[j]}')
            if j is not None and j not in s.y: raise ValueError(f'reading {s.arr.clist[j]} ...')
        return s.spectrogram(k, k2, trange, self.value('sdf')*1e3, self.value('sfmax'), avg*1e-3, thres, **opt)

    def spec_key(self, s):
        if s is None: return None
        opt = self.spec_options(s.arr)
        return (id(s), opt, self.value('sfmax'), self.value('sdf'), tuple(j in s.y for j in opt[:2]), len(s.failed), self.color_range())

    def mirnov_options(self, data):
        """Data of the coils in use, average [ms], threshold (None : not used), title of the Mirnov spectrogram."""
        t, y, y2, (c1, c2) = data
        if self.mir_mode.get() != 'cross': return (t, y, None), 0, None, f'{c1} power'
        if y2 is None: return (t, y, None), 0, None, f'{c1} power (no {c2} data)'
        avg = self.value('cavg')
        thres = self.value('thres') if avg == 0 else None # as the ECEI
        return (t, y, y2), avg, thres, f'{c1} x {c2} cross power, ' + (f'threshold {thres:g}' if avg == 0 else f'avg {avg:g} ms')

    def draw_tl_mirnov(self):
        """Mirnov spectrogram of the whole plasma on the Timeline (only when the tab is shown and something changed)."""
        if self.tl_mir is None or self.nb.select() != str(self.tl_tab): return
        ax, data = self.tl_mir
        data, avg, thres, title = self.mirnov_options(data)
        fmax, df = self.value('sfmax'), self.value('sdf') # as the ECEI
        key = (title, fmax, df, self.color_range())
        if key == self.tl_mir_key: return
        self.tl_mir_key = key
        view = self.tl_axes[0].get_xlim()
        for a in (*ax.images, *ax.texts): a.remove()
        ax.set_facecolor('lightgray')
        try:
            draw_spectrogram(ax, *mirnov_spectrogram(data, self.tl_range, df*1e3, fmax, avg*1e-3, thres), self.color_range())
        except ValueError as e:
            ax.text(0.5, 0.5, str(e), transform=ax.transAxes, ha='center', va='center', color='k')
        ax.text(0.005, 0.95, title, transform=ax.transAxes, ha='left', va='top', fontsize=7,
                bbox=dict(fc='w', ec='none', alpha=0.7, pad=1.5))
        ax.set_xlim(view) # an image changes the shared time axis
        self.tl_canvas.draw_idle()

    def draw_tl_ecei(self):
        """ECEI spectrogram of the whole plasma on the Timeline (only when the tab is shown and something changed)."""
        self.draw_tl_mirnov()
        s, ax = self.spec, self.tl_ecei_ax
        if ax is None or self.nb.select() != str(self.tl_tab): return
        key = (self.spec_key(s), self.tl_ecei_msg)
        if key == self.tl_ecei_key: return
        self.tl_ecei_key = key
        view = self.tl_axes[0].get_xlim()
        for m in self.tl_marks: m.remove() # one of them is on this panel ; drawn again by mark_timeline
        self.tl_marks = []
        ax.clear()
        ax.set_facecolor('lightgray') # no signal
        msg, title = self.tl_ecei_msg, ''
        if s is not None:
            title = self.spec_options(s.arr)[-1]
            try:
                draw_spectrogram(ax, *self.ecei_spectrogram(s, None, max_col=4000), self.color_range())
            except ValueError as e:
                msg = str(e)
        if msg: ax.text(0.5, 0.5, msg, transform=ax.transAxes, ha='center', va='center', color='k')
        if title:
            ax.text(0.005, 0.95, title, transform=ax.transAxes, ha='left', va='top', fontsize=7,
                    bbox=dict(fc='w', ec='none', alpha=0.7, pad=1.5))
        ax.set_ylabel('ECEI [kHz]', fontsize=9)
        ax.tick_params(labelsize=8, labelbottom=False)
        ax.set_xlim(view) # an image changes the shared time axis
        self.mark_timeline()

    def mark_timeline(self):
        """ECEI time range and selected time on the Timeline panels (only when the tab is shown)."""
        if self.tl_shot is None or self.nb.select() != str(self.tl_tab): return
        for m in self.tl_marks: m.remove()
        self.tl_marks = []
        if self.ecei is not None and self.shot == self.tl_shot:
            b = self.ecei
            for ax in self.tl_axes:
                self.tl_marks.append(ax.axvspan(b.time[0], b.time[-1], color='c', alpha=0.25, lw=0))
                self.tl_marks.append(ax.axvline(b.time[self.idx], color='r', lw=1.5, zorder=5))
        self.tl_canvas.draw_idle()

    def on_tl_press(self, event):
        self.tl_canvas.get_tk_widget().focus_set() # leave the entry fields (keys go to the viewer)
        use = event.button == 1 and event.xdata is not None and str(self.tl_toolbar.mode) == ''
        self.tl_press = event.xdata if use else None
        self.tl_back = self.tl_canvas.copy_from_bbox(self.tl_fig.bbox) if use else None

    def on_tl_draw(self, event):
        if self.tl_press is not None and event.canvas is self.tl_canvas: # drawn during a drag
            self.tl_back = self.tl_canvas.copy_from_bbox(self.tl_fig.bbox)

    def draw_tl_band(self, a=None, b=None):
        """Band of the time range during a drag; None : removed."""
        if self.tl_back is None: return
        fig, top, bottom = self.tl_fig, self.tl_axes[0].get_position().y1, self.tl_axes[-1].get_position().y0
        self.tl_canvas.restore_region(self.tl_back)
        if a is not None:
            x0, x1 = (fig.transFigure.inverted().transform((self.tl_axes[0].transData.transform((v, 0))[0], 0))[0] for v in (a, b))
            band = matplotlib.patches.Rectangle((x0, bottom), x1 - x0, top - bottom, transform=fig.transFigure, fc='orange', ec='k', alpha=0.35)
            band.set_figure(fig)
            band.draw(self.tl_canvas.get_renderer())
        self.tl_canvas.blit(fig.bbox)

    def on_tl_motion(self, event):
        if self.tl_press is not None and event.xdata is not None:
            a, b = sorted((self.tl_press, event.xdata))
            self.status.configure(text=f'{a:.3f} - {b:.3f} s  ({(b - a)*1e3:.0f} ms)', foreground='black')
            self.draw_tl_band(a, b)

    def on_tl_release(self, event):
        press, self.tl_press = self.tl_press, None
        if press is None: return
        self.draw_tl_band()
        self.tl_back = None
        if event.xdata is None:
            self.set_status('drag cancelled (released outside the panels)'); return
        a, b = sorted((press, event.xdata))
        if b - a < DRAG_MIN: # click
            t = self.ecei.time if self.ecei is not None and self.shot == self.tl_shot else None
            if t is not None and t[0] <= press <= t[-1]:
                self.select(self.ecei.index(press))
                self.set_status(f't = {t[self.idx]:.4f} s')
            else:
                self.set_status(f't = {press:.3f} s is not in the loaded ECEI time range (drag over a range to load it)')
            return
        self.vars['shot'].set(str(self.tl_shot))
        for k, v in (('t0', a), ('t1', b), ('et0', a), ('et1', b)):
            self.vars[k].set(f'{v:.4f}')
        if b - a > DRAG_MAX:
            self.set_status(f'{a:.3f}-{b:.3f} s is longer than {DRAG_MAX:g} s : press Load to read it', 'warn'); return
        self.load(to_viewer=True)

    def plot_ece(self):
        ax = self.ece_ax
        ax.clear()
        self.ece_lines = []
        if self.ece is not None:
            t, rpos, data, clist = self.ece
            self.ece_lines = [ax.plot(t, np.full(len(t), r), color='k', linewidth=0.7)[0] for r in rpos]
        else:
            ax.text(0.5, 0.5, 'no ECE data', transform=ax.transAxes, ha='center', color='gray')
        if self.ecei is not None:
            for i, b in self.datas.items(): ax.axhspan(np.min(b.R), np.max(b.R), color=DEV_COLORS[i], alpha=0.15, lw=0, label=b.arr.dev)
            ax.legend(fontsize=8, loc='upper right', ncol=3)
        ax.set_ylim([self.Rrange[0]*100 - 2, self.Rrange[1]*100 + 2])
        ax.set_xlim(self.etrange) # also the time range of the ECEI trace panel (shared axis)
        ax.set_ylabel('R [cm]')
        ax.tick_params(labelbottom=False) # time : trace panel below
        self.vline = ax.axvline(np.nan, color='r', alpha=0.8, animated=True)
        self.scale_ece()

    def scale_ece(self):
        """Height of the ECE traces, and the channels in use; the view (zoom) does not change."""
        if self.shot is None: return
        cm = self.value('ece_cm')
        if self.ece is not None:
            for ln, d, r, on in zip(self.ece_lines, self.ece[2], self.ece[1], self.ece_on()):
                ln.set_visible(on)
                ln.set_ydata(d*cm + r)
        self.ece_ax.set_title(f'#{self.shot} ECE' + (f', 1 std = {cm:g} cm' if self.ece is not None else ''), fontsize=10)
        self.draw_all()

    # The four time panels are slow to draw, and only their marks change with the selected time : draw_event keeps a
    # picture of the figure without the marks (animated artists), and draw_time() draws the marks and the right side on it.
    def draw_all(self):
        self.redraw = True
        self.canvas.draw_idle()

    def on_draw(self, event):
        """The figure was drawn completely, without the marks."""
        if event.canvas is not self.canvas or self.canvas.is_saving(): return # saved to a file, with the marks
        r = self.canvas.get_renderer()
        self.back = self.canvas.copy_from_bbox(self.fig.bbox)
        self.redraw = False
        self.draw_marks(r)

    def draw_marks(self, renderer):
        for m in (self.vline, self.trace_win, self.trace_vline, *self.spec_lines.values()):
            if m is not None: m.axes.draw_artist(m)

    def draw_time(self):
        if self.redraw or self.back is None or not self.canvas.get_tk_widget().winfo_viewable():
            self.draw_all(); return
        r = self.canvas.get_renderer()
        self.canvas.restore_region(self.back)
        white = matplotlib.patches.Rectangle((X_RIGHT, 0), 1 - X_RIGHT, 1, transform=self.fig.transFigure, fc=self.fig.get_facecolor(), lw=0)
        white.set_figure(self.fig)
        white.draw(r)
        for a in (self.head, *self.right_axes): a.draw(r)
        self.draw_marks(r)
        self.canvas.blit(self.fig.bbox)

    def update(self):
        self.check_spec()
        self.draw_tl_ecei()
        if self.ecei is None or self.vline is None:
            self.draw_all(); return
        b = self.ecei
        t = b.time[self.idx]
        self.vline.set_xdata([t, t])
        self.plot_spectrograms()
        self.plot_profile(t)
        ref, row = b.channel_index(self.value('ref')), self.value('row') - 1 # row -1 (field 0) : average of all rows
        self.show_value('time', float(f'{t:.6f}'))
        self.show_value('step', float(num(self.step/b.fs*1e6))) # as the text of the field, else it is marked as changed
        self.time_lbl.configure(text=f'sample {self.idx + 1} / {len(b.time)}')
        self.row_lbl.configure(text=f'row {row + 1}: z = {np.mean(b.z[row]):.1f} cm, 0 = vertical average' if row >= 0 else 'row 0 = vertical average')

        # images of all devices
        q, comb = self.quantity(b, t), self.combined()
        self.show_layout(comb)
        if comb: self.draw_combined({i: q if d is b else self.quantity(d, t) for i, d in self.datas.items()})
        else:
            for i, ax in enumerate(self.img_axes):
                d = self.datas.get(i)
                if d is None:
                    for a in (ax, self.caxes[i]): a.clear(); a.set_xticks([]); a.set_yticks([])
                    ax.text(0.5, 0.5, 'not loaded', transform=ax.transAxes, ha='center', va='center', color='gray')
                    ax.set_title(self.names[i], fontsize=10)
                else:
                    self.draw_image(i, d, q if d is b else self.quantity(d, t))
        self._place_images(comb)
        self.head.set_text(f'#{self.shot} ECEI at {t:.6f} s, filter {self.ftext()}\n{q["title"]}')

        # traces of one radial array of the active device, same quantity as the image : computed again only when something changed
        ax = self.trace_ax
        key = (id(b), b.version, self.mode.get(), q['par'], row, ref, q['scale'])
        if key != self._trace_key:
            self.trace_val = self.row_values(q['calc'], row)
            self.plot_traces(row, ref, q['scale'])
            self._trace_key = key
            self.redraw = True
        if self.trace_win is not None: self.trace_win.remove()
        self.trace_win = ax.axvspan(*q['win'], color='orange', alpha=0.3, animated=True)
        self.trace_vline.set_xdata([t, t])
        title = f'#{self.shot} ECEI {b.arr.dev} {f"row {row + 1}" if row >= 0 else "vertical average"}, filter {self.ftext()}, {q["sname"]}\n{q["title"]}'
        if title != ax.get_title():
            ax.set_title(title, fontsize=9)
            self.redraw = True
        x0, x1 = ax.get_xlim() # zoomed in and the time left the view (step, play) : follow it
        if not (x0 <= t <= x1) and (x1 - x0) < 0.99*(self.etrange[1] - self.etrange[0]):
            ax.set_xlim([t - (x1 - x0)/2, t + (x1 - x0)/2])
            self.redraw = True
        self.draw_time()
        self.mark_timeline()

    def quantity(self, b, t):
        """The selected quantity of a device at the time t : dict of
        val : value of each channel, clim, positive : colour limit, and colours from 0 (else -clim to clim), clabel : label,
        win : time window, title, calc : function of channel indices that gives the traces, par : its parameters,
        scale : height of the traces [cm], sname : text of it"""
        idx, clim_set, mode, positive = b.index(t), self.value('clim'), self.mode.get(), False
        if mode == 'corr':
            a = self.ecei if self.combined() else b # device of the reference channel
            ref = a.channel_index(self.channel(a.arr.slot, 'ref'))
            yref = a.data[ref]
            if a is not b and not (len(a.time) == len(b.time) and np.abs(a.time - b.time).max() < 0.1/b.fs): yref = np.interp(b.time, a.time, yref)
            nwin = int(np.clip(round(self.value('win')*1e-6*b.fs), 3, len(b.time) - 1)) # not longer than the data
            nlag = int(round(self.value('lag')*1e-6*b.fs))
            nlag = int(np.clip(nlag, -(len(b.time) - nwin - 1), len(b.time) - nwin - 1))
            val, win = b.correlation(idx, yref, nwin, nlag)
            clim = 1.0
            clabel = 'corr. coef.'
            par = (nwin, nlag, ref)
            calc = lambda ch: b.correlation_trace(ch, yref, nwin, nlag)
            scale = self.value('corr_cm')
            sname = f'corr. coef. 1 = {scale:g} cm'
            title = f'corr. with {a.clist[ref][5:] if self.combined() else "ref. channel"}, window {nwin/b.fs*1e6:g} us, lag {nlag/b.fs*1e6:g} us'
        elif mode == 'length':
            env_fc, lwin = b.env_opt[0], b.env_opt[3]
            val = b.length_trace(range(len(b.clist)), [t])[:, 0]
            win = (t - lwin*5e-4, t + lwin*5e-4)
            positive, clim = True, b.length_clim
            clabel = 'length [cm]'
            par = ()
            calc = b.length_trace
            scale = self.value('corr_cm')
            sname = f'length 1 cm = {scale:g} cm'
            title = f'radial corr. length of the envelope{f" < {env_fc:g} kHz" if env_fc > 0 else ""}, window {lwin:g} ms'
        else:
            navg = max(1, int(round(self.value('avg')*1e-6*b.fs)))
            i1 = max(0, idx - navg//2)
            win = (b.time[i1], b.time[min(len(b.time) - 1, i1 + navg - 1)])
            par = (navg,)
            scale = cm_std = self.value('ecei_cm')
            sname = f'1 std = {cm_std:g} cm'
            avg = f'average {navg/b.fs*1e6:g} us'
            if mode == 'env':
                val = b.env_intensity(idx, navg)
                calc = lambda ch: b.average_trace(b.env[ch], navg)
                env_fc, tau = b.env_opt[:2]
                positive = tau > 0 # above the baseline : colours from 0
                clim = b.env_clim if positive else 3.0
                clabel = '(I_env - I_base)/std' if positive else '(I_env - <I_env>)/std'
                title = f'fluctuation intensity (envelope{f" < {env_fc:g} kHz" if env_fc > 0 else ""}), {avg}'
            elif mode == 'std':
                std = np.where(b.std > 0, b.std, np.nan)
                val = b.intensity(idx, navg)/std
                calc = lambda ch: b.average_trace(b.data[ch]/std[ch][:, None], navg)
                clim = 3.0
                clabel = '(dI/I)/std'
                title = f'dI/I / std (std over {b.time[0]:.4f}-{b.time[-1]:.4f} s), {avg}'
            else:
                val = b.intensity(idx, navg)
                calc = lambda ch: b.average_trace(b.data[ch], navg)
                std = b.auto_clim/3 # median std of the live channels
                scale = cm_std/std if std > 0 else 1.0
                sname = f'dI/I {std:.2g} = {cm_std:g} cm'
                clim = b.auto_clim
                clabel = 'dI/I' if args.norm == 3 else 'I/<I> - 1'
                title = f'dI/I, {avg}'
        return dict(val=np.where(b.dead, np.nan, val), clim=clim if clim_set is None else clim_set, positive=positive, clabel=clabel,
                    win=win, title=title, calc=calc, par=par, scale=scale, sname=sname)

    def draw_channels(self, ax, slot, b, q, clim, ref=True):
        """Values and marks of a device in the panel ax; q : see quantity, ref : also its reference and comparison channel"""
        val, positive, active = q['val'], q['positive'], slot == self.slot
        img = val.reshape(b.nrow, b.ncol)
        cm = get_cmap('viridis' if positive else 'RdBu_r'); cm.set_bad('lightgray')
        opt = dict(cmap=cm, vmin=0 if positive else -clim, vmax=clim)
        interp = self.interp.get()
        out = interp_image(b.R, b.z, img, interp) if interp != 'none' else None
        if out is None: pc = ax.pcolormesh(b.R, b.z, np.ma.masked_invalid(img), shading='nearest', **opt)
        else: pc = ax.pcolormesh(*out, shading='gouraud', **opt)
        if b.dead.all():
            ax.text(b.R.mean(), b.z.mean(), 'no signal' if b.auto_dead.all() else 'no channel\nin use', ha='center', va='center')
        edge = [matplotlib.patheffects.withStroke(linewidth=2.5, foreground='w')] if positive else None # marks on dark colours
        R, z, mark = b.R.ravel(), b.z.ravel(), dict(clip_on=False, path_effects=edge)
        if not b.dead.all(): ax.plot(R[b.dead], z[b.dead], 'x', color='gray', markersize=4, **mark)
        if ref:
            j, k = b.channel_index(self.channel(slot, 'ref')), self.pair(b.arr)[1]
            ax.plot(R[j], z[j], 'k*', markersize=10, markerfacecolor='none', **mark)
            if k is not None: ax.plot(R[k], z[k], 'kD', markersize=6, markerfacecolor='none', **mark)
        if active: # radial array of the trace panel
            row = self.value('row') - 1
            ax.plot(b.R[row if row >= 0 else slice(None)], b.z[row if row >= 0 else slice(None)], '.', color='k', markersize=2.5, **mark)
        return pc

    def draw_colorbar(self, pc, cax, clim, q):
        cax.clear()
        cax.set_axes_locator(None) # each colorbar() wraps the previous locator -> RecursionError after ~500 updates
        bar = self.fig.colorbar(pc, cax=cax, orientation='horizontal')
        bar.set_label(q['clabel'], fontsize=8, labelpad=1)
        bar.set_ticks([0, clim/2, clim] if q['positive'] else [-clim, 0, clim])
        labels = bar.ax.set_xticklabels([f'{v:.2g}' for v in bar.get_ticks()], fontsize=8)
        labels[0].set_ha('left'); labels[-1].set_ha('right') # not into the next panel

    def draw_image(self, slot, b, q):
        """Image of a device; q : see quantity"""
        ax, active = self.img_axes[slot], slot == self.slot
        ax.clear()
        pc = self.draw_channels(ax, slot, b, q, q['clim'])
        for sp in ax.spines.values(): sp.set_linewidth(2 if active else 0.8)
        ax.set_title(f'{b.arr.dev} (active)' if active else b.arr.dev, fontsize=10, fontweight='bold' if active else 'normal')
        ax.set_xlabel('R [cm]', labelpad=1)
        ax.xaxis.set_major_locator(matplotlib.ticker.MaxNLocator(3))
        ax.tick_params(labelsize=8)
        ax.format_coord = self.format_coord({slot: q['val']})
        self.draw_colorbar(pc, self.caxes[slot], q['clim'], q)

    def draw_combined(self, qs):
        """All devices in one image, with the same colours; qs : {slot: see quantity}"""
        ax = self.comb_ax
        ax.clear()
        clim = self.common_clim(qs)
        for i, q in qs.items():
            b, active = self.datas[i], i == self.slot
            pc = self.draw_channels(ax, i, b, q, clim, ref=active) # one reference channel
            edge = lambda x: np.concatenate([x[0], x[1:, -1], x[-1, -2::-1], x[-2::-1, 0]]) # around the array
            ax.plot(edge(b.R), edge(b.z), color='k' if active else 'gray', lw=1.5 if active else 0.8)
            ax.text(b.R.mean(), 1.01, f'{b.arr.dev} (active)' if active else b.arr.dev, transform=ax.get_xaxis_transform(), ha='center',
                    va='bottom', fontsize=10, fontweight='bold' if active else 'normal')
        ax.set_xlabel('R [cm]', labelpad=1)
        ax.set_ylabel('z [cm]', labelpad=1)
        ax.tick_params(labelsize=8)
        ax.format_coord = self.format_coord({i: q['val'] for i, q in qs.items()})
        self.draw_colorbar(pc, self.comb_cax, clim, q)

    def common_clim(self, qs):
        """Color limit for all devices : as the automatic one of a device, but of the live channels of all of them."""
        q, mode = qs[self.slot], self.mode.get()
        live = [i for i in qs if not self.datas[i].dead.all()]
        if self.value('clim') is not None or not live: return q['clim']
        if mode == 'dI/I':
            std = np.median(np.concatenate([self.datas[i].std[~self.datas[i].dead] for i in live]))
            return 3*std if std > 0 else q['clim']
        return max(qs[i]['clim'] for i in live)

    def _place_images(self, comb=False):
        """Images with the same scale, equal in R and z, and the same z axis; the device at the smallest R is at the left,
        devices that are not loaded at the right."""
        datas = list(self.datas.values())
        def size(b, x): # half of a channel around the outer ones
            n = np.abs(np.diff(x, axis=1 if x is b.R else 0)).mean()/2
            return x.min() - n, x.max() + n
        z0, z1 = min(size(b, b.z)[0] for b in datas), max(size(b, b.z)[1] for b in datas)
        left, right, bottom, top, gap = 0.56, 0.985, 0.405, 0.91, 0.022
        aspect = self.fig.get_figheight()/self.fig.get_figwidth()
        slot = (right - left - 2*gap)/3
        width = {i: size(b, b.R) for i, b in self.datas.items()}
        cm = min((top - bottom)/(z1 - z0), slot/aspect/max(x1 - x0 for x0, x1 in width.values())) # figure height of 1 cm
        if comb:
            x0, x1 = min(v[0] for v in width.values()), max(v[1] for v in width.values())
            cm = min((top - bottom)/(z1 - z0), (right - left)/aspect/(x1 - x0))
            w, h = (x1 - x0)*cm*aspect, (z1 - z0)*cm
            x = left + (right - left - w)/2
            self.comb_ax.set_position([x, top - h, w, h])
            self.comb_cax.set_position([x, top - h - 0.065, w, 0.01])
            self.comb_ax.set_xlim(x0, x1); self.comb_ax.set_ylim(z0, z1)
            self._place_profile(left, right, top - h); return
        order = sorted(range(3), key=lambda i: self.datas[i].R.mean() if i in self.datas else np.inf)
        for n, i in enumerate(order): # n : place from the left, i : device
            ax, cax = self.img_axes[i], self.caxes[i]
            x0, x1 = width.get(i, (0, slot/aspect/cm))
            w, h = (x1 - x0)*cm*aspect, (z1 - z0)*cm
            x = left + n*(slot + gap) + (slot - w)/2
            ax.set_position([x, top - h, w, h])
            cax.set_position([x, top - h - 0.065, w, 0.01])
            if i in self.datas:
                ax.set_xlim(x0, x1); ax.set_ylim(z0, z1)
            first = n == 0
            ax.tick_params(labelleft=first)
            ax.set_ylabel('z [cm]' if first else '', labelpad=1)
        self._place_profile(left, right, top - h)

    def _place_profile(self, left, right, y):
        """Te profile in the space below the images, y : their lower edge"""
        self.prof_ax.set_position([left, 0.055, right - left, y - 0.065 - 0.085 - 0.055])

    def plot_spectrograms(self):
        """Mirnov coil and ECEI channels (raw data) in the ECE time range; drawn again only when something changed."""
        b = self.ecei
        s = self.spec if self.spec is not None and self.spec.arr is b.arr else None # not of another shot
        fmax, df = self.value('sfmax'), self.value('sdf') # as the ECEI
        t = b.time[self.idx]
        opt = dict(overlap=0.75, max_col=2000)
        mir, mir_avg, mir_thres, mir_title = (self.mirnov_options(self.mirnov) if self.mirnov is not None else
                                              (None, 0, None, self.coils[0]))
        mir_key = (id(self.mirnov), fmax, df, mir_title, self.color_range())
        ref_key = (id(b), self.spec_key(s), tuple(self.frange()))
        def mirnov():
            if mir is None: raise ValueError('no data')
            return mirnov_spectrogram(mir, self.etrange, df*1e3, fmax, mir_avg*1e-3, mir_thres, **opt)
        def ecei():
            if s is None: raise ValueError('no data')
            return self.ecei_spectrogram(s, self.etrange, **opt)
        def draw(ax, name, title, func, band):
            view = self.ece_ax.get_xlim()
            ax.clear()
            ax.set_facecolor('lightgray') # no signal
            try:
                out = func()
                draw_spectrogram(ax, *out, self.color_range())
                for v in band:
                    if 0 < v < out[1][-1]: ax.axhline(v, color='w', ls='--', lw=0.8, alpha=0.8)
            except ValueError as e:
                ax.text(0.5, 0.5, str(e), transform=ax.transAxes, ha='center', color='k')
            ax.set_xlim(view) # an image changes the shared time axis
            ax.tick_params(labelbottom=False)
            ax.set_ylabel('f [kHz]', labelpad=1)
            ax.set_title(title, fontsize=9)
            self.spec_lines[name] = ax.axvline(np.nan, color='r', alpha=0.8, animated=True)
            self.redraw = True
        if mir_key != self._mir_key:
            draw(self.mir_ax, 'mir', f'#{self.shot} Mirnov {mir_title}', mirnov, ())
            self._mir_key = mir_key
        if ref_key != self._ref_key:
            draw(self.ref_ax, 'ref', f'#{self.shot} {self.spec_options(b.arr)[-1]}, not filtered', ecei, self.frange())
            self._ref_key = ref_key
        for ln in self.spec_lines.values(): ln.set_xdata([t, t])

    def plot_spectra(self):
        """Cross power, coherence and cross phase of the reference and the comparison channel over the ECEI time range :
        dI/I (not filtered), or the envelope of the filtered dI/I (before 'Envelope low pass' and the baseline)."""
        b = self.ecei
        if b is None: self.set_status('Spectra: no ECEI data loaded', 'error'); return
        k, k2 = b.arr.pair(self.value('ref'), self.value('cmp'), True)
        if k == k2: self.set_status('Spectra: choose a comparison channel different from the reference', 'error'); return
        if self.lin_mode.get() == 'envelope': # as computed by the last filter job
            despiked, name = b.options[1], 'envelope of ' + ('dI/I' if self.ftext() == 'none' else self.ftext())
            x, y = (b.env_abs[j][b.tidx] for j in (k, k2))
        else:
            despiked, name = self.despike.get(), 'dI/I'
            x, y = (b.unfiltered(j, despiked) for j in (k, k2))
        try:
            out = linear_spectra(x, y, b.fs, self.value('sdf')*1e3)
        except (ValueError, ImportError) as e:
            self.set_status(f'Spectra: {e}', 'error'); return
        if self.lin_win is None or not self.lin_win.winfo_exists(): self._spectra_window()
        f, *spectra, num = out
        label = f'#{self.shot} {b.clist[k]}-{b.clist[k2]} {name}, {b.time[0]:.4f}-{b.time[-1]:.4f} s, {num} segments' + (', spikes removed' if despiked else '')
        key = (label, len(f))
        if key not in self.lin_keys: # else : plotted already
            color = f'C{len(self.lin_keys) % 10}'
            self.lin_keys.append(key)
            for ax, y in zip(self.lin_axes, spectra): ax.plot(f[1:], y[1:], '-', color=color, lw=1, label=label) # 0 : average removed
            self.lin_axes[1].axhline(1/np.sqrt(num), color=color, ls='--', lw=0.8)
            self.lin_axes[0].legend(fontsize=7, loc='lower left', bbox_to_anchor=(0, 1), frameon=False, borderaxespad=0.2) # above the panel
            self.lin_canvas.figure.subplots_adjust(top=max(0.6, 0.97 - 0.018*len(self.lin_keys)))
        self.lin_axes[0].set_xlim(0, min(self.value('sfmax'), f[-1]))
        self.lin_toolbar.update() # Home : this view
        self.lin_canvas.draw_idle()
        self.lin_win.lift()
        unused = [b.clist[j] for j in (k, k2) if b.dead[j]]
        self.set_status(f'Spectra: {label}, step {f[1]:.3g} kHz' + (f' ({", ".join(unused)} not in use)' if unused else ''), 'warn' if unused else 'info')

    def _spectra_window(self):
        win = self.lin_win = tk.Toplevel(self.root)
        win.title('ECEI spectra')
        win.geometry('646x697')
        win.bind('<Escape>', lambda e: win.destroy())
        fig = Figure(figsize=(6.4, 6.4))
        self.lin_canvas = FigureCanvasTkAgg(fig, master=win)
        bar = ttk.Frame(win, padding=(4, 0))
        bar.pack(side='bottom', fill='x')
        self.lin_toolbar = Toolbar(self.lin_canvas, bar, pack_toolbar=False)
        self.lin_toolbar.pack(side='left', fill='x', expand=True)
        ttk.Button(bar, text='Clear', command=self._clear_spectra).pack(side='right')
        self.lin_canvas.get_tk_widget().pack(fill='both', expand=True)
        fig.subplots_adjust(left=0.12, right=0.97, top=0.95, bottom=0.07, hspace=0.08)
        self.lin_axes = fig.subplots(3, 1, sharex=True)
        self._clear_spectra()

    def _clear_spectra(self):
        self.lin_keys = []
        for ax, name in zip(self.lin_axes, ('Cross power', 'Coherence', 'Cross phase [rad]')):
            ax.clear()
            ax.set_ylabel(name)
            ax.grid(alpha=0.3)
            ax.tick_params(labelbottom=ax is self.lin_axes[2])
        self.lin_axes[0].set_yscale('log')
        self.lin_axes[1].set_ylim(0, 1)
        self.lin_axes[2].set_ylim(-np.pi, np.pi)
        self.lin_axes[2].set_xlabel('Frequency [kHz]')
        self.lin_canvas.draw_idle()

    def plot_profile(self, t):
        """ECE Te profile at the time t."""
        ax = self.prof_ax
        ax.clear()
        for i, b in self.datas.items():
            ax.axvspan(np.min(b.R), np.max(b.R), color=DEV_COLORS[i], alpha=0.15, lw=0)
            ax.text(b.R.mean(), 0.02, b.arr.dev, transform=ax.get_xaxis_transform(), ha='center', color=DEV_COLORS[i], fontsize=8, clip_on=True)
        rel = self.prof_mode.get() == 'rel'
        name = '(Te-<Te>)/<Te>' if rel else 'ECE Te'
        title = name
        if self.prof is None:
            ax.text(0.5, 0.5, 'no data', transform=ax.transAxes, ha='center', color='gray')
        else:
            tt, R, Te = self.prof
            on = self.ece_on()
            R, Te = R[on], Te[on]
            if not on.any(): ax.text(0.5, 0.5, 'no ECE channel selected', transform=ax.transAxes, ha='center', color='gray')
            if self._prof_stat is None or self._prof_stat[0] != rel: # the same at all times
                avg = Te.mean(axis=1)
                val = (Te/np.where(avg > 0, avg, np.nan)[:, None] - 1)*100 if rel else Te # [%], [keV]
                good = val[np.isfinite(val).all(axis=1)]
                if len(good) == 0: lo, hi = 0, 1
                elif rel: hi = max(np.percentile(np.abs(good), 99), 0.1); lo = -hi # symmetric, short spikes (ELM) go out of the panel
                else: lo, hi = np.min(np.percentile(good, 0.1, axis=1)), np.max(np.percentile(good, 99.9, axis=1))
                pad = 0.1*max(hi - lo, 1e-3)
                self._prof_stat = (rel, avg, val, (lo - pad if rel else max(0, lo - pad), hi + pad))
            _, avg, val, ylim = self._prof_stat
            if rel: ax.axhline(0, color='gray', lw=1)
            else: ax.plot(R, avg, color='gray', lw=1, label='average')
            i = int(np.argmin(np.abs(tt - t)))
            if abs(tt[i] - t) < 2*(tt[1] - tt[0]): # the ECEI time range can be longer than the ECE one
                ax.plot(R, val[:, i], 'k.-', lw=1, markersize=4, label='at t')
                title = f'{name} at {tt[i]:.4f} s'
            else:
                title = f'{name} (t is out of the ECE time)'
            ax.set_ylim(ylim)
            if not rel: ax.legend(fontsize=7, loc='upper right')
        ax.set_xlim(self.Rrange[0]*100, self.Rrange[1]*100)
        ax.set_xlabel('R [cm]')
        ax.set_ylabel('change [%]' if rel else 'Te [keV]', labelpad=-3 if rel else None) # definition in the title
        ax.set_title(title, fontsize=9)

    def row_values(self, calc, row):
        """Values (channel, time) of one row, or the average over the rows without dead channels (row -1).
        calc : function of the channel indices."""
        b = self.ecei
        if row >= 0:
            return calc(np.arange(row*b.ncol, (row + 1)*b.ncol))
        total = np.zeros((b.ncol, len(b.time)))
        num_live = np.sum(~b.dead.reshape(b.nrow, b.ncol), axis=0)
        for r in range(b.nrow):
            j = np.flatnonzero(~b.dead[r*b.ncol:(r + 1)*b.ncol])
            if len(j) > 0: total[j] += calc(r*b.ncol + j)
        return total/np.where(num_live > 0, num_live, np.nan)[:, None]

    def plot_traces(self, row, ref, scale):
        """Lines of the channels of one row (self.trace_val); data are filled for the visible time range."""
        b, ax = self.ecei, self.trace_ax
        ax.clear() # keeps the time axis shared with the ECE panel ; callbacks are reset
        average = row < 0
        Rr = b.R.mean(axis=0) if average else b.R[row]
        dR = np.median(np.abs(np.diff(Rr))) if b.ncol > 1 else 1.0
        dead2 = b.dead.reshape(b.nrow, b.ncol)
        dead = dead2.all(axis=0) if average else dead2[row]
        if average:
            color, label = AVG_COLOR, f'average of rows 1-{b.nrow}'
            excluded = [c for c, d in zip(b.clist, b.dead) if d]
            names = [f'column {j + 1}, {b.nrow - n} of {b.nrow} ch' for j, n in enumerate(dead2.sum(axis=0))]
        else:
            color, label = ROW_COLORS[row % len(ROW_COLORS)], f'row {row + 1}: z = {np.mean(b.z[row]):.1f} cm'
            names = b.clist[row*b.ncol:(row + 1)*b.ncol]
            excluded = [c for c, d in zip(names, dead) if d]
        jref = ref - row*b.ncol if ref is not None and not average else -1 # position of the reference in the row
        self.trace_lines = []
        for j in range(b.ncol):
            if dead[j]: # gray, as exp_d3d_avalanche.py
                ln, = ax.plot([], [], color='lightgray', lw=0.7, zorder=1)
            elif j == jref:
                ln, = ax.plot([], [], color='r', lw=1.2, zorder=3)
            else:
                ln, = ax.plot([], [], color=color, lw=0.8, zorder=2)
            self.trace_lines.append((j, ln, scale, Rr[j]))
        ax.plot([], [], color=color, label=label)
        if 0 <= jref < b.ncol:
            ax.plot([], [], color='r', lw=1.2, label=f'{b.clist[ref]} (ref.)')
        if excluded:
            ax.plot([], [], color='lightgray', lw=0.7, label=('without ' if average else 'not used: ')
                    + (', '.join(excluded) if len(excluded) <= 6 else f'{len(excluded)} channels'))
        ax.legend(fontsize=7, loc='upper right', ncol=3, handlelength=1.2, columnspacing=0.8)
        self.trace_win = None
        self.trace_vline = ax.axvline(np.nan, color='r', alpha=0.8, animated=True)
        ax.set_ylim([Rr.min() - 1.5*dR, Rr.max() + 2.5*dR]) # room for the legend
        ax.set_xlim(self.ece_ax.get_xlim())
        ax.xaxis.set_major_locator(matplotlib.ticker.MaxNLocator(5))
        ax.set_xlabel('Time [s]')
        ax.set_ylabel('R [cm]')
        ax.yaxis.set_major_locator(matplotlib.ticker.MaxNLocator(6, integer=True)) # short labels
        def fmt(x, y):
            j = int(np.argmin(np.abs(Rr - y)))
            i = int(np.clip(np.searchsorted(b.time, x), 0, len(b.time) - 1))
            return (f't={x:.6f} s, R={y:.1f} cm | nearest {names[j]} (R={Rr[j]:.1f} cm): '
                    f'{self.trace_val[j, i]:.3g}' + (' (not used)' if dead[j] else ''))
        ax.format_coord = fmt
        ax.callbacks.connect('xlim_changed', lambda a: self.fill_traces())
        self.fill_traces()

    def fill_traces(self):
        """Data of the trace lines in the visible time range; min/max of bins if there are too many samples."""
        b = self.ecei
        if b is None or not self.trace_lines: return
        x0, x1 = self.trace_ax.get_xlim()
        i0 = max(0, np.searchsorted(b.time, x0) - 1)
        i1 = min(len(b.time), np.searchsorted(b.time, x1) + 1)
        n = i1 - i0
        nb = n//TRACE_NPIX if n > 2*TRACE_NPIX else 1 # samples in a bin
        m = n//nb*nb
        if nb > 1:
            tt = np.repeat(b.time[i0:i0 + m:nb], 2)
        else:
            tt = b.time[i0:i1]
        for j, ln, scale, R0 in self.trace_lines:
            d = self.trace_val[j, i0:i0 + m]
            if nb > 1:
                d = d.reshape(-1, nb)
                d = np.column_stack([d.min(axis=1), d.max(axis=1)]).ravel()
            ln.set_data(tt, d*scale + R0)
        self.draw_all()

    def set_view(self, xlim):
        """Time range of the four panels; Back of the toolbar returns to the previous one."""
        if self.toolbar._nav_stack() is None: self.toolbar.push_current() # Home
        self.ece_ax.set_xlim(xlim)
        self.toolbar.push_current()
        self.draw_all()

    def zoom_span(self):
        """The time panels to 'Time span' around the selected time."""
        if self.ecei is None: return
        t, w = self.ecei.time[self.idx], self.value('span')*1e-3
        self.set_view([t - w/2, t + w/2])

    def zoom_full(self):
        """The time panels to the ECE time range."""
        if self.ecei is not None: self.set_view(self.etrange)

    def nearest(self, slots, x, y):
        """Device and channel index nearest to the position (R, z) [cm]"""
        d = {i: (self.datas[i].R.ravel() - x)**2 + (self.datas[i].z.ravel() - y)**2 for i in slots}
        slot = min(d, key=lambda i: d[i].min())
        return slot, int(np.argmin(d[slot]))

    def format_coord(self, vals):
        """vals : {slot: value of each channel} of the devices in the panel"""
        def fmt(x, y):
            slots = [i for i in vals if i in self.datas]
            if not slots: return ''
            i, k = self.nearest(slots, x, y)
            return f'R={x:.1f} cm, z={y:.1f} cm | nearest {self.datas[i].clist[k]}: {vals[i][k]:.3g}'
        return fmt

    # ------------------------------------------------------------- events
    def on_click(self, event):
        self.canvas.get_tk_widget().focus_set() # leave the entry fields (keys go to the viewer)
        if event.button != 1 or str(self.toolbar.mode) != '' or self.ecei is None or event.xdata is None: # zoom or pan in use
            return
        b = self.ecei
        if event.inaxes in self.time_axes:
            if not (b.time[0] <= event.xdata <= b.time[-1]):
                self.set_status(f'{event.xdata:.4f} s is out of the ECEI time range {b.time[0]:g}-{b.time[-1]:g} s : nearest time taken', 'warn')
            self.scrub = event.xdata
            self.select(b.index(event.xdata))
        elif event.inaxes in (*self.img_axes, self.comb_ax): # that device is active, and the channel its reference
            slots = list(self.datas) if event.inaxes is self.comb_ax else [self.img_axes.index(event.inaxes)]
            if slots[0] not in self.datas: return
            slot, k = self.nearest(slots, event.xdata, event.ydata)
            b = self.datas[slot]
            self.sel[slot]['ref'] = b.cnum[k] # used if this device was not active
            self.set_device(slot)
            self.vars['ref'].set(f'{b.cnum[k]:04d}')
            self.apply('ref')

    def on_drag(self, event):
        """The selected time follows the mouse while the button is down in the time panels."""
        if self.scrub is None or event.inaxes not in self.time_axes: return
        self.scrub = event.xdata
        if self.scrub_job is None: self.scrub_job = self.root.after(10, self.on_scrub) # only the last position is drawn

    def on_scrub(self):
        self.scrub_job = None
        if self.scrub is not None and self.ecei is not None: self.select(self.ecei.index(self.scrub))

    def on_release(self, event):
        if self.scrub_job is not None:
            self.root.after_cancel(self.scrub_job)
            self.on_scrub()
        self.scrub = None

    def on_key(self, event):
        w = event.widget
        if isinstance(w, (tk.Entry, ttk.Entry, tk.Text)) or event.state & MODIFIERS: # not for the viewer
            return
        k = event.keysym
        if k == 'space' and isinstance(w, (tk.Button, tk.Checkbutton, ttk.Button, ttk.Checkbutton, ttk.Radiobutton)): return # presses that button
        if k in ('Right', 'd'): self.move(1)
        elif k in ('Left', 'a'): self.move(-1)
        elif k in ('Up', 'w'): self.set_step(2)
        elif k in ('Down', 'x'): self.set_step(0.5)
        elif k == 'space': self.toggle_play()

    def show_value(self, key, v):
        """Value of a field that the viewer changes; a text that is being typed stays."""
        typing = self.ents[key].cget('bg') == CHANGED and self.root.focus_get() is self.ents[key]
        self.applied[key] = v
        if typing: self._mark(key)
        else: self._set_field(key, self.field_text(key), applied=False)

    def select(self, idx):
        self.idx = int(np.clip(idx, 0, len(self.ecei.time) - 1))
        self.update()

    def move(self, n):
        if self.ecei is not None: self.select(self.idx + n*self.step)

    def step_samples(self, us):
        return int(np.clip(round(us*1e-6*self.ecei.fs), 1, max(1, len(self.ecei.time)//2)))

    def set_step(self, k, us=None):
        """Step x k, or the step us [us]."""
        if self.ecei is None: return
        self.step = self.step_samples(self.step/self.ecei.fs*1e6*k if us is None else us)
        self.update()

    def toggle_play(self):
        self.playing = not self.playing and self.ecei is not None
        self.play_btn.configure(text='Pause' if self.playing else 'Play')
        if self.play_job is not None:
            self.root.after_cancel(self.play_job); self.play_job = None
        if self.playing:
            if self.idx >= len(self.ecei.time) - 1: self.idx = 0 # from the start again
            self.on_timer()

    def on_timer(self):
        self.play_job = None
        if not self.playing: return
        if self.idx >= len(self.ecei.time) - 1:
            self.toggle_play(); return
        self.play_job = self.root.after(150, self.on_timer)
        self.move(1)


if __name__ == '__main__':
    root = tk.Tk()
    app = App(root)
    root.mainloop()
    sys.stdout.flush()
    os._exit(0) # a thread that still reads hdf5 data would block the normal exit (nothing is written)
