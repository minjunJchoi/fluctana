"""
Author: Minjun J. Choi (mjchoi@kfe.re.kr)

Description: This code reads the DIII-D data from the key diagnostics hdf5 file if it exists, or using OMFITmdsValue,
             and saves the key diagnostics data in the hdf5 file (mds_to_hdf5; see imas_to_hdf5() in westdata.py)

Acknowledgement: Dr. L. Bardoczi

HDF5 structure (KEYDIAG_PATH/{shot:06d}/DIIID.{shot:06d}.h5, saved by mds_to_hdf5()) :
    /.attrs         SHOT
    /{cname}/TIME   time [s], hard-linked between channels of the same clist if they have the same time base
    /{cname}/DATA   data
    /{cname}.attrs  RPOS [m], ZPOS [m], APOS [rad] (0 if not available), NODE, TRANGE (time range of data),
                    SAVE_TRANGE (trange given to mds_to_hdf5),
                    POS_TRANGE (trange of Bt average for ECE positions),
                    RHO (rho of profile fits; zipfit_ne), UNIT (profile channels; unit in MDSplus)
"""

import os
import re
import io
import contextlib
import functools
import numpy as np
import h5py
# import pidly
import traceback
from datapath import data_path
try:
    import omfit_classes.omfit_mds as om
except ImportError:
    om = None

#### VAR to NODE
# TECE01--TECE40 : calibrated ECE
# Bt : toroidal field
# DENSITY : plasma density from EFIT01
# TAUE : energy confinement time
# BETAN : normalized beta
# CERQROTCT1--T48 : toroidal velocity from CER

VAR_NODE = {'ne':'DENR0F', 'Da04':'FS04', 'NBI_15L':'PINJ_15L', 'NBI_15R':'PINJ_15R', 'n1_amp':'n1rms', 'n2_amp':'n2rms'}

#### profile channels from 2D nodes of MDSplus trees : cname = prefix + channel number (from 1)
# ts_core_ne01, ts_core_ne02, ... : Thomson scattering (core, vertical chords) ne [m^-3], R and Z of each chord
# zipfit_ne001, zipfit_ne002, ... : ZIPFIT ne profile; channel = rho grid point (rho in self.rho; RHO attribute in hdf5 file)
TREE_CHANNELS = {
    'ts_core_ne': {'tree': 'ELECTRONS', 'node': r'\ELECTRONS::TOP.TS.BLESSED.CORE:DENSITY', 'time': r'\ELECTRONS::TOP.TS.BLESSED.CORE:TIME',
                   'r': r'\ELECTRONS::TOP.TS.BLESSED.CORE:R', 'z': r'\ELECTRONS::TOP.TS.BLESSED.CORE:Z', 'width': 2},
    'zipfit_ne': {'tree': 'ELECTRONS', 'node': r'\ELECTRONS::TOP.PROFILE_FITS.ZIPFIT:EDENSFIT', 'width': 3},
}
TREE_CNAME = re.compile(r'^({:s})(\d+)$'.format('|'.join(TREE_CHANNELS.keys())), re.IGNORECASE)

# key diagnostics hdf5 files (KEYDIAG_PATH/{shot:06d}/DIIID.{shot:06d}.h5) saved by mds_to_hdf5()
KEYDIAG_PATH = '/cscratch/share/choiminjun/keydiag_data/' # on omega
if not os.path.exists('/cscratch/share/choiminjun/'):
    KEYDIAG_PATH = '/Users/mjchoi/Work/data/DIIID/keydiag_data/' # on local machine
KEYDIAG_PATH = data_path('DIIID/keydiag_data', KEYDIAG_PATH) # $FLUCTANA_DATA if it is set

# clists saved in hdf5 file; each clist is one kind of data
# (pointnames found without tree name; a channel that is not found is skipped and listed at the end)
# 'prefix*' : all channels of TREE_CHANNELS[prefix] in diiiddata.py (e.g. ts_core_ne01, ..., ts_core_ne40)
HDF5_CLIST = [['bt'], ['ip'], ['kappa'], ['pinj'], ['echpwr'], ['echpwrc'], ['fs04'], ['taue'], ['rpi_lg1a'], ['spi1_phd'], ['denv3f'],
              ['betan'], ['betap'], ['density'], ['denr0f'],
              ['n1rms', 'n2rms'],
              ['mpi66m307d'],                       # Mirnov coil (LFS midplane toroidal array, 307 deg; fast data)
              [f'ece{i}' for i in range(1,41)], # slow ECE
              # control targets and measurements of PCS (PTDATA)
              ['iptipp'],                           # Ip target
              ['dstdenp', 'dssdenest'],             # density target and line-averaged density of PCS
              ['vloop'],                            # loop voltage
              ['prad_tot'],                         # total radiated power
              ['iu30', 'c79'],                      # 3D coil current (I-coil, C-coil; one coil each)
              ['ecoila', 'ecoilb'],                 # E-coil current
              [f'f{i}{ab}' for i in range(1,10) for ab in 'ab'], # F-coil currents (F1A--F9B)
              # equilibrium (EFIT01)
              ['q95'], ['li'], ['wmhd'],
              ['rsurf', 'zsurf', 'aminor'],         # geometric center, minor radius
              ['rmaxis', 'zmaxis'],                 # magnetic axis
              ['rxpt1', 'zxpt1', 'rxpt2', 'zxpt2'], # X points (-9.99 if there is no X point)
              ['tritop', 'tribot'],                 # upper and lower triangularity
              ['drsep'], ['gapin', 'gapout'],
              # profiles
              [f'tece{i:02d}' for i in range(1,41)], # calibrated ECE Te
              [f'ceratit{i}' for i in range(1,49)],  # tangential CER (CERAUTO) Ti, toroidal rotation, R position
              [f'cerarotct{i}' for i in range(1,49)],
              [f'cerart{i}' for i in range(1,49)],
              ['ts_core_ne*'],                      # Thomson core ne [m^-3] (vertical chords; RPOS, ZPOS of each chord)
              ['zipfit_ne*']]                       # ZIPFIT ne profile (RHO of each channel)

class DiiidData():
    def __init__(self, shot, clist, trange=[2,4], source='auto', tree=None):
        # source = 'auto' : channels in the key diagnostics hdf5 file are read from the file (data and positions),
        #                   others from MDSplus. With MDSplus available, data are read from MDSplus if the file does not cover trange
        # source = 'mds'  : MDSplus only (used by mds_to_hdf5() to make the file)
        # source = 'h5'   : hdf5 file only
        # tree = None     : pointnames (PTDATA, MDSplus tag), or profile channels of TREE_CHANNELS (e.g. ts_core_ne01)
        # tree = 'EFIT01' : cname is a node of the tree (e.g. r'\TOP.RESULTS.AEQDSK.Q95'; 1D data)
        self.shot = shot
        self.source = source
        self.tree = tree
        self.fname = '{:s}{:06d}/DIIID.{:06d}.h5'.format(KEYDIAG_PATH, shot, shot)

        self.clist = self.expand_clist(clist)

        # get channel posistions
        self.channel_position(trange)

        # data quality
        self.good_channels = np.ones(len(self.clist))
        self.offlev = np.zeros(len(self.clist))
        self.offstd = np.zeros(len(self.clist))
        self.siglev = np.zeros(len(self.clist))
        self.sigstd = np.zeros(len(self.clist))

        self.time = None
        self.data = None

    def get_data(self, trange, norm=0, atrange=[1.0, 1.1], res=0, verbose=1):
        if norm == 0:
            if verbose == 1: print('Data is not normalized')
        elif norm == 1:
            if verbose == 1: print('Data is normalized by trange average')
        elif norm == 2:
            if verbose == 1: print('Data is normalized by atrange average')

        self.trange = trange
        self.time = None
        self.data = None

        # # open idl
        # idl = pidly.IDL('/fusion/usc/opt/idl/idl84/bin/idl')

        # --- loop starts --- #
        clist_temp = self.clist.copy()
        for i, cname in enumerate(clist_temp):

            # load data (time [s])
            try:
                h5node = self.h5_node(cname, trange=trange)
                if h5node is not None:
                    t, v = self.read_h5(h5node)
                    where = self.fname
                elif self.source == 'h5':
                    raise ValueError(f'{cname} is not in {self.fname} for trange {trange}')
                elif om is None:
                    raise ValueError(f'no omfit_classes, and {cname} is not in {self.fname}')
                else:
                    #idl.pro('gadat,time,data,/alldata',node,self.shot,XMIN=self.trange[0]*1000.0,XMAX=self.trange[1]*1000.0)
                    t, v = self.read_mds(cname)
                    where = 'MDSplus' if self.tree is None else f'MDSplus {self.tree}'

                if norm == 2:
                    av = v[(t >= atrange[0])*(t <= atrange[1])]
                    if len(av) == 0: raise ValueError(f'no data in atrange {atrange}')

                # data resize; channels are put on the time base of the first channel
                tidx = (t >= trange[0])*(t <= trange[1])
                if self.time is None:
                    self.time = t[tidx]
                    self.fs = round(1/(t[1] - t[0])/1000)*1000
                    if self.fs == 0: # slow signal (< 500 Hz)
                        self.fs = 1/(t[1] - t[0])
                    v = v[tidx]
                elif np.array_equal(t[tidx], self.time):
                    v = v[tidx]
                else:
                    v = np.interp(self.time, t, v) # different time base

                if verbose == 1: print("Read {:d} - {:s} from {:s} (number of data points = {:d})".format(self.shot, cname, where, len(v)))

                if norm == 1:
                    v = v/np.mean(v) - 1
                elif norm == 2:
                    v = v/np.mean(av) - 1

                # expand dimension - concatenate
                v = np.expand_dims(v, axis=0)
                if self.data is None:
                    self.data = v
                else:
                    self.data = np.concatenate((self.data, v), axis=0)
            except Exception as e:
                self.clist.remove(cname)
                if verbose == 1:
                    print('Failed {:d} : {:s}. {:s} is removed'.format(self.shot, VAR_NODE.get(cname, cname), cname))
                    print(f"Error: {e}")
                    traceback.print_exc()
        # --- loop ends --- #

        # # close idl
        # idl.close()

        # positions of remaining channels
        self.channel_position(trange) # update channel positions with trange

        # # check data quality
        # self.find_bad_channel()

        return self.time, self.data

    def find_bad_channel(self):
        # auto-find bad
        for c in range(len(self.clist)):
            # check signal level
            if self.siglev[c] > 0.01:
                ref = 100*self.offstd[c]/self.siglev[c]
            else:
                ref = 100
            if ref > 30:
                self.good_channels[c] = 0
                print('LOW signal level channel {:s}, ref = {:g}%, siglevel = {:g} V'.format(self.clist[c], ref, self.siglev[c]))

            # check bottom saturation
            if self.offstd[c] < 0.001:
                self.good_channels[c] = 0
                print('SAT offset data  channel {:s}, offstd = {:g}%, offlevel = {:g} V'.format(self.clist[c], self.offstd[c], self.offlev[c]))

            # check top saturation.
            if self.sigstd[c] < 0.001:
                self.good_channels[c] = 0
                print('SAT signal data  channel {:s}, offstd = {:g}%, siglevel = {:g} V'.format(self.clist[c], self.sigstd[c], self.siglev[c]))

    def read_mds(self, cname):
        # time [s], data (1D) of cname from MDSplus
        if self.tree is None and TREE_CNAME.match(cname):
            ch = tree_channel(self.shot, cname)
            return ch['time'], ch['data']
        temp = om.OMFITmdsValue(server='DIII-D', treename=self.tree, shot=self.shot, TDI=VAR_NODE.get(cname, cname))
        t, v = temp.dim_of(0), temp.data()
        if t is None or v is None or np.size(v) < 2: # failed PTDATA call returns [0]
            raise ValueError('no data in MDSplus')
        return np.asarray(t)/1000.0, np.asarray(v) # [ms] -> [s]

    def h5_node(self, cname, trange=None):
        # name of cname in the key diagnostics hdf5 file, or None if it is not used (source, tree, file, channel, trange)
        if self.source == 'mds' or self.tree is not None or not os.path.exists(self.fname):
            return None
        with h5py.File(self.fname, 'r') as fin:
            for node in [cname, cname.lower(), VAR_NODE.get(cname, cname).lower()]:
                if node in fin:
                    if trange is not None and om is not None and self.source == 'auto':
                        # trange requested when saved (SAVE_TRANGE), or time range of data with 50 ms margin (old files)
                        attrs = fin[node].attrs
                        tr = attrs['SAVE_TRANGE'] if 'SAVE_TRANGE' in attrs else np.array(attrs.get('TRANGE', [-np.inf, np.inf])) + [-0.05, 0.05]
                        if trange[0] < tr[0] - 1e-6 or trange[1] > tr[1] + 1e-6:
                            return None # not covered by the file; read from MDSplus
                    return node
        return None

    def read_h5(self, node):
        # time [s], data of node in the key diagnostics hdf5 file
        with h5py.File(self.fname, 'r') as fin:
            return np.array(fin[node]['TIME']), np.array(fin[node]['DATA'])

    def channel_position(self, trange):  # Needs updates ####################
        cnum = len(self.clist)
        self.rpos = np.zeros(cnum)  # R [m]
        self.zpos = np.zeros(cnum)  # z [m]
        self.apos = np.zeros(cnum)  # angle [rad]
        self.rho = np.full(cnum, np.nan)  # rho of profile fits (e.g. zipfit_ne)

        nodes = [self.h5_node(cname) for cname in self.clist]
        ece_rpos = None
        fin = h5py.File(self.fname, 'r') if any(node is not None for node in nodes) else None
        try:
            for c, cname in enumerate(self.clist):
                if nodes[c] is not None: # positions saved in the key diagnostics hdf5 file
                    attrs = fin[nodes[c]].attrs
                    self.rpos[c] = attrs.get('RPOS', 0.0)
                    self.zpos[c] = attrs.get('ZPOS', 0.0)
                    self.apos[c] = attrs.get('APOS', 0.0)
                    self.rho[c] = attrs.get('RHO', np.nan)
                elif om is None or self.tree is not None:
                    continue
                elif TREE_CNAME.match(cname): # profile channels
                    try:
                        ch = tree_channel(self.shot, cname)
                        self.rpos[c], self.zpos[c], self.rho[c] = ch['r'], ch['z'], ch['rho']
                    except Exception:
                        pass
                elif cname.upper().startswith('ECE') or cname.upper().startswith('TECE'): # ECE (Bt from MDSplus)
                    if ece_rpos is None:
                        ece_rpos = self.ece_position(trange)
                    if cname.upper().startswith('ECE') and len(cname) < 6:
                        self.rpos[c] = ece_rpos[int(int(cname[3:]) - 1)]
                    else:
                        self.rpos[c] = ece_rpos[int(int(cname[-2:]) - 1)]
        finally:
            if fin is not None: fin.close()

    def ece_position(self, trange):
        # cold resonance R [m] of 40 ECE channels (2nd harmonic) with Bt averaged over trange
        R0 = 1.67 # [m]
        m = 2
        # Bt = 1.9 ################## [T]
        # print(f'[Warning]: ECE positions are calculated using Bt={Bt} T')
        temp = om.OMFITmdsValue(server='DIII-D', shot=self.shot, TDI='bt')
        time_bt, data_bt = temp.dim_of(0)/1000.0, temp.data() # [ms] -> [s]
        idx = np.where((time_bt >= trange[0])*(time_bt <= trange[1]))
        Bt = np.mean(data_bt[idx])
        print(f'ECE positions are calculated using B ~ Bt = {Bt} T for trange {trange}')

        ece_freq = np.concatenate((np.arange(83.5, 98.5 + 1, 1), np.arange(98.5, 113.5 + 1, 1), np.arange(115.5, 129.5 + 2, 2))) # RF frequency (center [GHz])
        return 27.99*m*np.abs(Bt)*R0/ece_freq # [m]

    def expand_clist(self, clist):
        # IN : List of channel names (e.g. 'LFS1201-1208').
        # OUT : Expanded list (e.g. 'LFS1201', ..., 'LFS1208')
        pass

        return clist


@functools.lru_cache(maxsize=16)
def read_tree_node(shot, prefix):
    # 2D node of TREE_CHANNELS[prefix] : dict of time [s], data [channel, time], r, z, rho [channel] (NaN if not available), unit
    item = TREE_CHANNELS[prefix]
    val = lambda node: om.OMFITmdsValue(server='DIII-D', treename=item['tree'], shot=shot, TDI=node, quiet=True)
    v = val(item['node'])
    data = v.data()
    if data is None or np.ndim(data) != 2:
        raise ValueError('no 2D data in MDSplus {:s} {:s}'.format(item['tree'], item['node']))
    data = np.asarray(data, dtype=float)

    rho = None
    if 'time' in item:
        time = np.asarray(val(item['time']).data(), dtype=float)
    else: # time and rho from the dimensions of the node
        d0, d1 = np.asarray(v.dim_of(0), dtype=float), np.asarray(v.dim_of(1), dtype=float)
        time, rho = (d1, d0) if np.nanmax(np.abs(d0)) < 2 else (d0, d1) # rho <= ~1.2
    if data.shape[0] == len(time) and data.shape[1] != len(time):
        data = data.T # [channel, time]

    nch = data.shape[0]
    r = np.asarray(val(item['r']).data(), dtype=float) if 'r' in item else np.zeros(nch)
    z = np.asarray(val(item['z']).data(), dtype=float) if 'z' in item else np.zeros(nch)
    rho = np.asarray(rho, dtype=float) if rho is not None else np.full(nch, np.nan)
    return {'time': time/1000.0, 'data': data, 'r': r, 'z': z, 'rho': rho, 'unit': v.units()} # [ms] -> [s]

def tree_channel(shot, cname):
    # one channel of TREE_CHANNELS (e.g. ts_core_ne01) : dict of time [s], data, r, z, rho, unit
    m = TREE_CNAME.match(cname)
    prefix, n = m.group(1).lower(), int(m.group(2))
    node = read_tree_node(shot, prefix)
    if n < 1 or n > node['data'].shape[0]:
        raise IndexError('{:s} : {:d} channels in MDSplus'.format(cname, node['data'].shape[0]))
    c = n - 1
    return {'time': node['time'], 'data': node['data'][c,:], 'r': node['r'][c], 'z': node['z'][c], 'rho': node['rho'][c], 'unit': node['unit']}

def tree_channel_list(shot, prefix):
    # all channel names of TREE_CHANNELS[prefix] in MDSplus (e.g. ts_core_ne01, ..., ts_core_ne40)
    node = read_tree_node(shot, prefix)
    return ['{:s}{:0{:d}d}'.format(prefix, n, TREE_CHANNELS[prefix]['width']) for n in range(1, node['data'].shape[0] + 1)]


class NoDataError(ValueError):
    pass

def read_channel(shot, cname, trange):
    # read each channel separately; a failed channel does not affect the others
    # NoDataError : the channel has no data for this shot (e.g. diagnostic not used); failed PTDATA call returns [0]
    if TREE_CNAME.match(cname):
        try:
            tree_channel(shot, cname)
        except Exception as e:
            raise NoDataError(f'no data in MDSplus for this shot ({e})')
    else:
        temp = om.OMFITmdsValue(server='DIII-D', shot=shot, TDI=VAR_NODE.get(cname, cname), quiet=True)
        if temp.data() is None or np.size(temp.data()) < 2:
            raise NoDataError('no data in MDSplus for this shot')

    log = io.StringIO()
    g = None
    try:
        with contextlib.redirect_stdout(log), contextlib.redirect_stderr(log):
            g = DiiidData(shot=shot, clist=[cname], trange=trange, source='mds')
            g.get_data(trange, norm=0)
    except Exception as e:
        log.write(f'\nError: {e}') # after the original error, if any

    if g is None or g.data is None:
        errors = [line for line in log.getvalue().splitlines() if line.startswith('Error: ')]
        raise ValueError(errors[0][7:] if len(errors) > 0 else 'no data')

    return g.time, g.data[0,:]


def plasma_trange(shot, trange, frac=0.8):
    # time range [s] where |Ip| > frac*max|Ip| in trange (Ip flattop); trange if Ip is not available
    temp = om.OMFITmdsValue(server='DIII-D', shot=shot, TDI='ip', quiet=True)
    t, ip = temp.dim_of(0), temp.data()
    if t is None or ip is None or np.size(ip) < 2:
        return list(trange)
    t = np.asarray(t)/1000.0 # [ms] -> [s]
    ip = np.abs(np.asarray(ip))
    idx = (t >= trange[0])*(t <= trange[1])
    if not np.any(idx):
        return list(trange)
    t, ip = t[idx], ip[idx]
    on = np.where(ip > frac*np.max(ip))[0]
    return [float(t[on[0]]), float(t[on[-1]])]


def mds_to_hdf5(shot, trange=[1,5], pos_trange=None, clists=None):
    # save HDF5_CLIST data of shot from MDSplus to hdf5 file
    # pos_trange : trange of Bt average for ECE positions (None : Ip flattop in trange; Bt changes before and after the plasma)
    # clists (e.g. [['ece1', 'ece2']]) : add (overwrite) only these to the existing file
    mode = 'w' if clists is None else 'a'
    if clists is None: clists = HDF5_CLIST
    if pos_trange is None: pos_trange = plasma_trange(shot, trange)
    print(f'{shot} : Bt for ECE positions is averaged over {pos_trange[0]:.3f} - {pos_trange[1]:.3f} s')

    fname = '{:s}{:06d}/DIIID.{:06d}.h5'.format(KEYDIAG_PATH, shot, shot)

    # make directory if necessary
    os.makedirs(os.path.dirname(fname), exist_ok=True)

    failed, nodata = [], []
    with h5py.File(fname, mode) as fout:
        fout.attrs['SHOT'] = shot

        for clist in clists:
            if len(clist) == 1 and clist[0].endswith('*'): # all channels of a profile node
                try:
                    clist = tree_channel_list(shot, clist[0][:-1])
                except Exception as e:
                    nodata.append(clist[0])
                    continue
            added = []
            time0, tset = None, None
            for cname in clist:
                try:
                    time, data = read_channel(shot, cname, trange)
                except NoDataError:
                    nodata.append(cname)
                    continue
                except Exception as e:
                    print(f'Failed {shot} : {cname}. Error: {e}')
                    failed.append(cname)
                    continue

                # add data
                if cname in fout:
                    del fout[cname] # overwrite
                grp = fout.create_group(cname)

                if time0 is not None and np.array_equal(time, time0):
                    grp['TIME'] = tset # hard link (no copy)
                else:
                    time0, tset = time, grp.create_dataset('TIME', data=time, compression='gzip')
                grp.create_dataset('DATA', data=data, compression='gzip')

                m = TREE_CNAME.match(cname)
                grp.attrs['NODE'] = VAR_NODE.get(cname, cname) if m is None else \
                    '{:s}[{:d}]'.format(TREE_CHANNELS[m.group(1).lower()]['node'], int(m.group(2)) - 1) # 2D node[channel]
                grp.attrs['TRANGE'] = [time[0], time[-1]]
                grp.attrs['SAVE_TRANGE'] = trange
                grp.attrs['POS_TRANGE'] = pos_trange
                added.append(cname)

            if len(added) == 0: continue

            # add channel positions
            try:
                g = DiiidData(shot=shot, clist=added, trange=pos_trange, source='mds')
                rpos, zpos, apos, rho = g.rpos, g.zpos, g.apos, g.rho
            except Exception as e:
                print(f'Failed {shot} : positions of {added}. Error: {e}')
                rpos = zpos = apos = rho = np.full(len(added), np.nan)
            for c, cname in enumerate(added):
                fout[cname].attrs['RPOS'] = rpos[c] # [m]
                fout[cname].attrs['ZPOS'] = zpos[c] # [m]
                fout[cname].attrs['APOS'] = apos[c] # [rad]
                if TREE_CNAME.match(cname):
                    fout[cname].attrs['RHO'] = rho[c]
                    fout[cname].attrs['UNIT'] = str(tree_channel(shot, cname)['unit'])

            print('Added', added)

    print('Saved', fname)
    if len(nodata) > 0: print(f'No data in MDSplus for {shot} : {nodata}')
    if len(failed) > 0: print(f'** Failed for {shot} (check these) : {failed}')

    return fname


def expand_clist(clist):
    # IN : List of channel names (e.g. '').
    # OUT : Expanded list (e.g. '', ..., '')

    pass

    return clist

if __name__ == "__main__":
    pass

    #### ======== Save key diagnostics data in hdf5 file (on omega; MDSplus via omfit_classes) ========
    # File : KEYDIAG_PATH/{shot:06d}/DIIID.{shot:06d}.h5 (KEYDIAG_PATH = /cscratch/share/choiminjun/keydiag_data/ on omega)
    # Channels : HDF5_CLIST (pointnames, and 'prefix*' for all channels of a profile node in TREE_CHANNELS)
    # A channel without data in MDSplus is skipped ('No data in MDSplus for ...');
    # check the channels in '** Failed for ...' at the end.
    # Run in the fluctana directory, e.g. python3 diiiddata.py after uncommenting below.

    # shot_list = [203012, 203013, 203014]
    # trange = [0, 6] # [s]
    # for shot in shot_list:
    #     mds_to_hdf5(shot, trange=trange) # new file (overwrites the existing file)


    #### ======== Add (or overwrite) selected channels to the existing hdf5 file ========
    # clists : list of clists (one kind of data each); the other channels in the file are kept
    # for shot in shot_list:
    #     mds_to_hdf5(shot, trange=trange, clists=[['ts_core_ne*'], ['zipfit_ne*']]) # Thomson core ne, ZIPFIT ne
    #     mds_to_hdf5(shot, trange=trange, clists=[[f'ece{i}' for i in range(1,41)]]) # slow ECE
    #     mds_to_hdf5(shot, trange=trange, clists=[['mpi66m307d']]) # a pointname
    #
    # To save a new kind of data in every file, add its clist to HDF5_CLIST above
    # (e.g. ['prad_tot'] for a pointname, or ['ts_core_te*'] after adding 'ts_core_te' to TREE_CHANNELS).
    # Then check the file with analysis/verify_d3d_keydiag_data.py -shot {shot}


    #### ======== Read data (local machine or omega) ========
    # DiiidData reads a channel from the hdf5 file if it is in the file (data and positions),
    # otherwise from MDSplus (only on omega). Use source='mds' or source='h5' to force one.
    # g = DiiidData(shot=203012, clist=[f'ece{i}' for i in range(20,31)])
    # g.get_data(trange=[2, 3])                       # g.time [s], g.data [channel, time], g.rpos [m]
    # g = DiiidData(shot=203012, clist=['ts_core_ne10', 'ts_core_ne11'])
    # g.get_data(trange=[2, 3])                       # g.rpos, g.zpos [m] of Thomson chords
    # g = DiiidData(shot=203012, clist=[f'zipfit_ne{i:03d}' for i in range(1, 102)])
    # g.get_data(trange=[2, 3])                       # g.rho : rho of each channel
    # g = DiiidData(shot=203012, clist=[r'\TOP.RESULTS.AEQDSK.Q95'], tree='EFIT01') # node of a tree (MDSplus only)
    # g.get_data(trange=[2, 3])
    #
    # With FluctAna : A.add_data(dev='DIII-D', shot=203012, clist=['ece20', 'ece21'], trange=[2, 3], norm=0)
    #                 A.add_data(dev='DIII-D', shot=203012, tree='EFIT01', clist=[r'\TOP.RESULTS.AEQDSK.Q95'], trange=[2, 3], norm=0)


    #### ======== Plot slow ECE data in the hdf5 file ========
    # import matplotlib.pyplot as plt
    # shot = 203012
    # with h5py.File('{:s}{:06d}/DIIID.{:06d}.h5'.format(KEYDIAG_PATH, shot, shot), 'r') as fin:
    #     for cname in [f'ece{i}' for i in range(1,41)]:
    #         if cname not in fin: continue
    #         plt.plot(fin[cname]['TIME'][:], fin[cname]['DATA'][:], label='{:s} R={:.3f} m'.format(cname, fin[cname].attrs['RPOS']))
    # plt.xlabel('Time [s]')
    # plt.ylabel('ECE')
    # plt.legend(fontsize=6, ncol=2)
    # plt.show()
