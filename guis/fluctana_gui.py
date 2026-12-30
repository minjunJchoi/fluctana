"""
fluctana GUI : python3 tkinter version of the OMFIT module "Fluctana"

  python3 fluctana_gui.py
  python3 fluctana_gui.py -dev KSTAR -shot 23359 -trange 6.8 7.0

Layout and functions of the buttons follow docs/OMFIT-Fluctana Tutorial.pdf
  omfitx.py           : widgets with the look of OMFITx
  fluctana_scripts.py : analysis scripts run by the buttons
"""

import argparse
import copy
import json
import os
import queue
import threading
import tkinter as tk
import traceback
from tkinter import messagebox, ttk

import matplotlib
matplotlib.use('TkAgg')
import matplotlib.pyplot as plt

import omfitx
from omfitx import CheckBox, ComboBox, Entry, GuiError, same_row, separator
from omfitx import parse_int, parse_list, parse_number, parse_pair

import fluctana_scripts as scripts

FAVORITES = os.path.expanduser('~/.fluctana_gui.json') # favorite shots, written only by the heart button

FULL_HELP = 'Check if users are working with the complex valued diagnostics data or doing some analyses which require the full spectrum.'
NODE_HELP = 'Use the MDSplus node name for data archived in the MDSplus server.'

# default channels of each diagnostics (example of the tutorial) ; empty for the others
DEFAULT_CHANNELS = {('ref', 'ECEI_GT'): ['ECEI_GT1202', 'ECEI_GT1203'], ('target', 'ECEI_GT'): ['ECEI_GT1302', 'ECEI_GT1303']}


def initial_settings():
    # SettingsNamelist.txt of the OMFIT module (parts used in the GUI), except analysisTime in [s] and the default channels
    return {
        'EXPERIMENT': {'device': 'KSTAR', 'shot': 23359},
        'DIAG': {'ref_diagnostics': 'ECEI_GT', 'ref_channels': list(DEFAULT_CHANNELS['ref', 'ECEI_GT']),
                 'target_diagnostics': 'ECEI_GT', 'target_channels': list(DEFAULT_CHANNELS['target', 'ECEI_GT'])},
        'ANALYSIS': {
            'checkParameters': {'sample_diagnostics': 'ECEI_GT', 'sample_channels': [], 'sample_ch1': ['MC1T05'], 'sample_ch2': ['MC1T06']},
            'basicParameters': {
                'analysisTime': [2.3, 2.4], 'detrend': False, 'norm': 1, 'cmode': 'Fourier',
                'Fourier': {'nfft': 512, 'full': False, 'window': 'hann', 'overlap': 0.5},
                'wavelet': {'mother': 'morlet', 'tavg': 2000, 'df': 5, 'full': False}},
            'filterParameters': {'applyForRef': False, 'applyForTgt': False, 'SVD': {'cutoff': 1.0},
                                 'FIR': {'kind': False, 'frange': [50, 0], 'sharp': 0.01}},
            'correlationPara': {'snum': 0},
            'linearSpecPara': {'snum': 0, 'frange': [30, 60], 'kstep': 0.01},
            'statPara': {'hurst': {'fitrange': [100, 1000], 'bins': 200}, 'ch': {'q': 2, 'd': 5, 'bins': 1},
                         'intmit': {'qstep': 0.3, 'overlap': 0.2, 'bins': 50, 'fitrange': [20, 100]}}}}


class FluctanaGUI:
    def __init__(self, root, settings=None):
        self.root = root
        self.settings = settings or initial_settings()
        self.outputs = {}     # figures open for overplot
        self.memory = {}      # selected channels of each diagnostics
        self.last_diag = {}   # last diagnostics of each device
        self.fields = []
        self.buttons = []
        self.busy = False
        self.queue = queue.Queue()

        root.title('fluctana GUI')
        root.report_callback_exception = self.report_exception
        root.protocol('WM_DELETE_WINDOW', self.close)
        omfitx.set_style(root)

        # status, at the bottom
        self.status = tk.StringVar(root, 'Ready')
        ttk.Label(root, textvariable=self.status, relief='sunken', padding=(4, 2)).pack(side='bottom', fill='x')

        main = ttk.Frame(root, padding=6)
        main.pack(fill='both', expand=True)
        self.make_experiment(main)
        self.make_diagnostics(main)
        self.make_basic(main)
        self.make_filter(main)
        self.make_analysis(main)

        self.update_diag_options()

        root.update_idletasks()
        root.minsize(root.winfo_reqwidth(), 0)

    #### ---------------------- helpers ----------------------
    def field(self, cls, *args, **kwargs):
        f = cls(*args, **kwargs)
        self.fields.append(f)
        return f

    def button(self, parent, text, command, **kwargs):
        b = ttk.Button(parent, text=text, command=command, **kwargs)
        self.buttons.append(b)
        return b

    def report_exception(self, etype, value, tb):
        # errors in tkinter callbacks
        if issubclass(etype, GuiError):
            self.show_error(value)
        else:
            traceback.print_exception(etype, value, tb)
            self.show_error(f'{etype.__name__} : {value}\n(See the terminal for details)')

    def show_error(self, message):
        self.status.set('Error : ' + str(message).split('\n')[0])
        messagebox.showerror('fluctana GUI', str(message), parent=self.root)

    def show_notes(self, notes):
        if notes:
            print('\n'.join(notes))
            messagebox.showwarning('fluctana GUI', '\n'.join(notes), parent=self.root)

    def close(self):
        plt.close('all')
        self.root.destroy()

    def parameters(self):
        """read all entries and return a copy of the settings"""
        self.commit_shot()
        for f in self.fields:
            try:
                f.commit()
            except GuiError as e:
                if f.winfo_ismapped(): raise
                print(f'{e}\nThe last valid value is used') # hidden entry, not used now
                f.refresh()
        return copy.deepcopy(self.settings)

    def run(self, name, load, plot):
        """load(p) in a worker thread, then plot(p, results of load) in the main thread"""
        if self.busy: return
        p = self.parameters()
        self.set_busy(True, f'Running : {name} ...')

        def work():
            try:
                self.queue.put(('done', load(p)))
            except GuiError as e:
                self.queue.put(('error', str(e)))
            except Exception as e:
                traceback.print_exc()
                self.queue.put(('error', f'{type(e).__name__} : {e}\n(See the terminal for details)'))

        threading.Thread(target=work, daemon=True).start()
        self.root.after(50, self.poll, name, p, plot)

    def poll(self, name, p, plot):
        try:
            state, result = self.queue.get_nowait()
        except queue.Empty:
            self.root.after(50, self.poll, name, p, plot)
            return
        try:
            if state == 'error': raise GuiError(result)
            plot(p, result)
            self.status.set(f'Done : {name}')
        finally: # an error is shown by report_exception
            self.set_busy(False)

    def set_busy(self, busy, message=None):
        self.busy = busy
        for b in self.buttons:
            b.state(['disabled' if busy else '!disabled'])
        self.root.configure(cursor='watch' if busy else '')
        if message: self.status.set(message)

    #### ---------------------- device, shot ----------------------
    def make_experiment(self, parent):
        exp = self.settings['EXPERIMENT']
        row = same_row(parent, (1, 1, 0))
        self.device = ComboBox(row, exp, 'device', 'Device', {d: d for d in scripts.DEVICES}, callback=lambda old: self.change_experiment(old, exp['shot']))
        self.device.grid(row=0, column=0, sticky='ew')

        f = ttk.Frame(row)
        f.grid(row=0, column=1, sticky='ew')
        f.columnconfigure(1, weight=1)
        ttk.Label(f, text='Shot =').grid(row=0, column=0, padx=(4, 4))
        self.shot = tk.StringVar(f, str(exp['shot']))
        self.shot_box = ttk.Combobox(f, textvariable=self.shot, style='White.TCombobox', font='FluctanaFont', width=10, postcommand=self.list_favorites)
        self.shot_box.grid(row=0, column=1, sticky='ew')
        for seq in ['<Return>', '<FocusOut>', '<<ComboboxSelected>>']:
            self.shot_box.bind(seq, lambda event: self.try_commit_shot())

        heart = ttk.Button(row, text='\u2665+', style='Small.TButton', command=self.add_favorite)
        heart.grid(row=0, column=2, padx=4)
        omfitx.Tooltip(heart, 'Add this shot to the favorite shots of the device, listed in the shot menu.')

    def read_favorites(self):
        try:
            with open(FAVORITES) as f:
                return json.load(f)
        except (OSError, ValueError):
            return {}

    def list_favorites(self):
        self.shot_box.configure(values=self.read_favorites().get(self.settings['EXPERIMENT']['device'], []))

    def add_favorite(self):
        self.commit_shot()
        exp = self.settings['EXPERIMENT']
        favorites = self.read_favorites()
        favorites[exp['device']] = sorted(set(favorites.get(exp['device'], []) + [exp['shot']]))
        with open(FAVORITES, 'w') as f:
            json.dump(favorites, f)
        self.status.set('Added {device} #{shot} to the favorite shots'.format(**exp))

    def commit_shot(self):
        exp, old = self.settings['EXPERIMENT'], self.settings['EXPERIMENT']['shot']
        try:
            shot = parse_int(self.shot.get())
            if shot <= 0: raise ValueError
        except ValueError:
            raise GuiError(f"Cannot read 'Shot' = {self.shot.get()}")
        if shot != old:
            exp['shot'] = shot
            self.change_experiment(exp['device'], old)

    def try_commit_shot(self):
        try:
            self.commit_shot()
        except GuiError as e:
            self.status.set(str(e))

    def change_experiment(self, old_device, old_shot):
        # channels selected for the device are kept if the diagnostics is available
        self.update_diag_options(old_device)

    #### ---------------------- Diagnostics and channels ----------------------
    def location(self, desc):
        return self.settings['ANALYSIS']['checkParameters'] if desc == 'sample' else self.settings['DIAG']

    def make_diag_rows(self, parent, desc, label, clabel, help=None, extra=None):
        loc = self.location(desc)
        row = same_row(parent, (1, 0, 0), uniform=False)
        diag = self.field(ComboBox, row, loc, f'{desc}_diagnostics', label, {}, default='', help='Select the diagnostics', callback=lambda old: self.change_diag(desc, old))
        diag.grid(row=0, column=0, sticky='ew')
        self.button(row, 'Add chs.', lambda: self.select_channels(desc, 'add')).grid(row=0, column=1, padx=2)
        self.button(row, 'Remove chs.', lambda: self.select_channels(desc, 'remove')).grid(row=0, column=2, padx=2)

        row = same_row(parent, (1, 0), uniform=False)
        channels = self.field(Entry, row, loc, f'{desc}_channels', clabel, parse=lambda text: scripts.expand_channels(parse_list(text)), default=[], help=help, multiline=True, width=40)
        channels.grid(row=0, column=0, sticky='ew')
        if extra: self.button(row, extra[0], extra[1]).grid(row=0, column=1, padx=2)
        return diag, channels

    def make_diagnostics(self, parent):
        separator(parent, 'Diagnostics and channels')
        self.diag = {}
        self.diag['ref'] = self.make_diag_rows(parent, 'ref', 'Reference diagnostics', 'Reference channels   ', help=NODE_HELP)
        self.diag['target'] = self.make_diag_rows(parent, 'target', 'Target diagnostics   ', 'Target channels      ', help=NODE_HELP)

    def update_diag_options(self, old_device=None):
        exp = self.settings['EXPERIMENT']
        device = exp['device']
        options = scripts.set_diag_list(device, exp['shot'])
        first = next(iter(options))
        for desc, (diag, channels) in self.diag.items():
            old = diag.get()
            diag.set_options(options)
            diag.default = first
            if old in options and old_device in (None, device):
                diag.refresh()
            else: # diagnostics of the other device or campaign
                self.memory[(old_device or device, desc, old)] = list(channels.get())
                self.last_diag[(old_device or device, desc)] = old
                last = self.last_diag.get((device, desc))
                self.location(desc)[f'{desc}_diagnostics'] = next(d for d in (last, old, first) if d in options)
                diag.refresh()
                channels.set(self.memory.get((device, desc, diag.get()), []))
            channels.default = DEFAULT_CHANNELS.get((desc, diag.get()), []) # for the D button

    def change_diag(self, desc, old):
        # store and restore the selected channels of each diagnostics
        device = self.settings['EXPERIMENT']['device']
        diag, channels = self.diag[desc]
        try:
            channels.commit()
        except GuiError as e:
            print(e)
        self.memory[(device, desc, old)] = list(channels.get())
        channels.default = DEFAULT_CHANNELS.get((desc, diag.get()), []) # for the D button
        channels.set(self.memory.get((device, desc, diag.get()), channels.default))

    def select_channels(self, desc, operation):
        def diag(p): # after the entries are read
            return (p['ANALYSIS']['checkParameters'] if desc == 'sample' else p['DIAG'])[f'{desc}_diagnostics']

        def current():
            exp = self.settings['EXPERIMENT']
            return exp['device'], exp['shot'], self.location(desc)[f'{desc}_diagnostics']

        def get_channels(d):
            return list(self.location(d)[f'{d}_channels'])

        def plot(p, channels):
            opened = p['EXPERIMENT']['device'], p['EXPERIMENT']['shot'], diag(p)

            def set_channels(d, clist):
                if current() != opened:
                    self.status.set('Ignored : the figure is for {:s} #{:d} {:s}'.format(*opened))
                    return
                self.diag[d][1].set(clist)

            scripts.ChannelSelector(p, channels, diag(p), desc, operation, get_channels, set_channels)

        self.run('select channels', lambda p: scripts.load_channels(p, diag(p)), plot)

    #### ---------------------- Basic parameters ----------------------
    def make_basic(self, parent):
        separator(parent, 'Basic parameters')
        basic = self.settings['ANALYSIS']['basicParameters']

        self.time = self.field(Entry, parent, basic, 'analysisTime', 'Analysis time window [s]', parse=parse_pair, default=[2.3, 2.4],
                               help='The analysis will be done using the data of this period.')
        self.time.pack(fill='x')

        row = same_row(parent)
        self.field(ComboBox, row, basic, 'detrend', 'Detrend option  ', {'none': False, 'mean': 0, 'linear fit': 1}, default=False,
                   help="'none' = do nothing, 'mean' = subtract a time average from the data, 'linear fit' = subtract a linear fit from the data. "
                        "(Spectral and correlation analyses of FluctAna subtract the average of each segment also for 'none'.)"
                   ).grid(row=0, column=0, sticky='ew')
        self.field(ComboBox, row, basic, 'norm', 'Norm. option  ', {'none': 0, 'mean': 1, 'low-pass': 3}, default=1,
                   help="'none' = do nothing, 'mean' = normalize the data by its time average, 'low-pass' = normalize the data by its low-frequency component."
                   ).grid(row=0, column=1, sticky='ew')

        self.field(ComboBox, parent, basic, 'cmode', 'Calculation base', {'Fourier basis': 'Fourier', 'Wavelet basis': 'wavelet', 'Other': False},
                   default='Fourier', help='Required to be specified for correlation and spectral analyses.',
                   callback=lambda old: self.show_cmode()).pack(fill='x')

        # Fourier or wavelet parameters
        self.cmode_frame = ttk.Frame(parent)
        self.cmode_frame.pack(fill='x')
        self.cmode_frames = {'Fourier': ttk.Frame(self.cmode_frame), 'wavelet': ttk.Frame(self.cmode_frame)}

        par = basic['Fourier']
        row = same_row(self.cmode_frames['Fourier'])
        self.nfft = self.field(Entry, row, par, 'nfft', 'NFFT            ', parse=parse_int, default=256,
                               help="Higher 'NFFT' values result in finer frequency resolution but more uncertainty (a lower number of ensembles).")
        self.nfft.grid(row=0, column=0, sticky='ew')
        self.field(CheckBox, row, par, 'full', 'Full (-fN~fN)', default=False, help=FULL_HELP).grid(row=0, column=1, sticky='ew')
        row = same_row(self.cmode_frames['Fourier'])
        self.field(ComboBox, row, par, 'window', 'Window function ', {'rectangular': 'rectwin', 'hann': 'hann', 'hamming': 'hamm', 'kaiser': 'kaiser', 'HFT248D': 'HFT248D'},
                   default='hann', help='The kind of the window function to be applied in the FFT.').grid(row=0, column=0, sticky='ew')
        self.field(Entry, row, par, 'overlap', 'Overlap', parse=parse_number, default=0.5,
                   help='The optimal overlap ratio between data segments (ensembles) depends on the kind of the window function.').grid(row=0, column=1, sticky='ew')

        par = basic['wavelet']
        row = same_row(self.cmode_frames['wavelet'])
        self.field(ComboBox, row, par, 'mother', 'Mother wavelet  ', {'Morlet': 'morlet', 'none': False}, default='morlet',
                   help='Mother wavelet for the continuous wavelet transform. (FluctAna always uses the Morlet wavelet)').grid(row=0, column=0, sticky='ew')
        self.field(Entry, row, par, 'tavg', 'Intg. win. [us] ', parse=parse_number, default=1000,
                   help='The period (in microseconds!) over which a time average of the wavelet transform is done.').grid(row=0, column=1, sticky='ew')
        row = same_row(self.cmode_frames['wavelet'])
        self.field(Entry, row, par, 'df', 'Freq. res. [kHz]', parse=parse_number, default=2,
                   help='The frequency resolution of the continuous wavelet transform.').grid(row=0, column=0, sticky='ew')
        self.field(CheckBox, row, par, 'full', 'Full (-fN~fN)', default=False,
                   help='Check for analyses which require the full spectrum. The wavelet basis supports real data only : use the Fourier basis for complex data.'
                   ).grid(row=0, column=1, sticky='ew')
        self.show_cmode()

    def show_cmode(self):
        for f in self.cmode_frames.values(): f.pack_forget()
        cmode = self.settings['ANALYSIS']['basicParameters']['cmode']
        if cmode:
            self.cmode_frames[cmode].pack(fill='x')
        else: # a frame without children keeps its height
            self.cmode_frame.configure(height=1)

    #### ---------------------- Filtering parameters ----------------------
    def make_filter(self, parent):
        separator(parent, 'Filtering parameters (optional)')
        par = self.settings['ANALYSIS']['filterParameters']

        row = same_row(parent)
        for i, (key, name, data) in enumerate([('applyForRef', 'Ref.', 'reference'), ('applyForTgt', 'Tgt.', 'target')]):
            self.field(CheckBox, row, par, key, f'Apply for {name}', default=False, callback=lambda old: self.show_filter(),
                       help=f'Check if users want to apply some filters on the {data} data before doing any analysis.').grid(row=0, column=i, sticky='ew')

        self.filter_outer = ttk.Frame(parent)
        self.filter_outer.pack(fill='x')
        self.filter_frame = f = ttk.Frame(self.filter_outer)
        self.field(ComboBox, f, par['FIR'], 'kind', 'FIR filter      ', {'FIR pass': 'FIR_pass', 'FIR block': 'FIR_block', 'none': False}, default=False,
                   help='Users can select the pass or block filter.').pack(fill='x')
        row = same_row(f)
        self.field(Entry, row, par['FIR'], 'frange', 'Freq. lim. [kHz]', parse=parse_pair, default=[0, 50],
                   help='End points to specify the frequency band. For the pass filter, [0, f2] : low-pass, [f1, 0] : high-pass, [f1, f2] : band-pass.'
                   ).grid(row=0, column=0, sticky='ew')
        self.field(Entry, row, par['FIR'], 'sharp', 'Sharpness ', parse=parse_number, default=0.01,
                   help='This determines the sharpness of the filter response near the cut off value.').grid(row=0, column=1, sticky='ew')
        self.field(Entry, f, par['SVD'], 'cutoff', 'SVD cut off     ', parse=parse_number, default=1,
                   help='The portion of remaining components (0 < cutoff <= 1) : all components remain for cutoff = 1, i.e. no filtering.').pack(fill='x')
        self.show_filter()

    def show_filter(self):
        par = self.settings['ANALYSIS']['filterParameters']
        if par['applyForRef'] or par['applyForTgt']:
            self.filter_frame.pack(fill='x')
        else:
            self.filter_frame.pack_forget()
            self.filter_outer.configure(height=1)

    #### ---------------------- Analysis ----------------------
    def make_analysis(self, parent):
        separator(parent, 'Analysis')
        self.tabs = ttk.Notebook(parent)
        self.tabs.pack(fill='both', expand=True, pady=(4, 0))
        for name, make in [('Check', self.make_check), ('Correlation', self.make_correlation), ('Lin. spec. anal.', self.make_linear),
                           ('Nonlin. spec. anal.', self.make_nonlinear), ('Stat. anal.', self.make_stat)]:
            f = ttk.Frame(self.tabs, padding=4)
            self.tabs.add(f, text=name)
            make(f)

    def wide_button(self, parent, text, command):
        b = self.button(parent, text, command)
        b.pack(fill='x', pady=2)
        return b

    def make_check(self, parent):
        par = self.settings['ANALYSIS']['checkParameters']
        self.diag['sample'] = self.make_diag_rows(parent, 'sample', 'Sample diagnostics', 'Sample channels   ', help=NODE_HELP, extra=('Check', self.check_raw))

        row = same_row(parent, (0, 1, 0, 1), uniform=False)
        self.button(row, 'Cross power spectrogram between', self.check_cross).grid(row=0, column=0, padx=2)
        channels = lambda text: scripts.expand_channels(parse_list(text))
        self.field(Entry, row, par, 'sample_ch1', '', parse=channels, default=['MC1T05'], width=14).grid(row=0, column=1, sticky='ew')
        ttk.Label(row, text='and').grid(row=0, column=2)
        self.field(Entry, row, par, 'sample_ch2', '', parse=channels, default=['MC1T06'], width=14).grid(row=0, column=3, sticky='ew')

    def make_correlation(self, parent):
        self.wide_button(parent, 'PLOT cross correlation, correlation coefficient', lambda: self.run_correlation('raw'))
        self.field(Entry, parent, self.settings['ANALYSIS']['correlationPara'], 'snum', 'Sample channel number', parse=parse_int, default=0).pack(fill='x')
        self.wide_button(parent, 'PLOT cross correlation coefficient image', lambda: self.run_correlation('image'))

    def make_linear(self, parent):
        par = self.settings['ANALYSIS']['linearSpecPara']
        self.wide_button(parent, 'PLOT cross power, coherence, phase', lambda: self.run_linear('raw'))
        row = same_row(parent)
        self.field(Entry, row, par, 'snum', 'Sample channel number', parse=parse_int, default=0).grid(row=0, column=0, sticky='ew')
        self.field(Entry, row, par, 'frange', 'Freq. range [kHz]', parse=parse_pair, default=[0, 20]).grid(row=0, column=1, sticky='ew')
        self.wide_button(parent, 'PLOT cross RMS, summed coherence, phase velocity', lambda: self.run_linear('image'))
        self.field(Entry, parent, par, 'kstep', 'K step [cm^-1]', parse=parse_number, default=0.01).pack(fill='x')
        self.wide_button(parent, 'PLOT local wavenumber-frequency spectrum', lambda: self.run_linear('SKw'))

    def make_nonlinear(self, parent):
        self.wide_button(parent, 'PLOT bicoherence', self.run_bicoherence)
        ttk.Button(parent, text='PLOT nonlinear energy transfer (not included yet)', state='disabled').pack(fill='x', pady=2)

    def make_stat(self, parent):
        par = self.settings['ANALYSIS']['statPara']
        self.stat_tabs = tabs = ttk.Notebook(parent)
        tabs.pack(fill='both', expand=True)
        f = {}
        for name in ['S, K', 'Hurst', 'CH', 'Intermittency']:
            f[name] = ttk.Frame(tabs, padding=4)
            tabs.add(f[name], text=name)

        self.wide_button(f['S, K'], 'PLOT Skewness and Kurtosis', lambda: self.run_stat('sk'))

        self.field(Entry, f['Hurst'], par['hurst'], 'fitrange', 'Fitting range [us]', parse=parse_pair, default=[100, 1000]).pack(fill='x')
        self.field(Entry, f['Hurst'], par['hurst'], 'bins', 'Bins              ', parse=parse_int, default=100).pack(fill='x')
        self.wide_button(f['Hurst'], 'PLOT Hurst exponent', lambda: self.run_stat('hurst'))

        row = same_row(f['CH'], (1, 1, 1))
        for i, (key, label, default) in enumerate([('q', 'Downsample q', 10), ('d', 'Dimension', 6), ('bins', 'Bins', 1)]):
            self.field(Entry, row, par['ch'], key, label, parse=parse_int, default=default, width=6).grid(row=0, column=i, sticky='ew')
        self.wide_button(f['CH'], 'PLOT Complexity and Entropy', lambda: self.run_stat('ch'))

        # default values of the OMFIT GUI are those of CH by mistake : use values of SettingsNamelist.txt
        row = same_row(f['Intermittency'])
        self.field(Entry, row, par['intmit'], 'qstep', 'q step', parse=parse_number, default=0.3).grid(row=0, column=0, sticky='ew')
        self.field(Entry, row, par['intmit'], 'overlap', 'Overlap           ', parse=parse_number, default=0.2).grid(row=0, column=1, sticky='ew')
        row = same_row(f['Intermittency'])
        self.field(Entry, row, par['intmit'], 'bins', 'Bins  ', parse=parse_int, default=50).grid(row=0, column=0, sticky='ew')
        self.field(Entry, row, par['intmit'], 'fitrange', 'Fitting range [us]', parse=parse_pair, default=[20, 100]).grid(row=0, column=1, sticky='ew')
        self.wide_button(f['Intermittency'], 'PLOT Intermittency', lambda: self.run_stat('intmit'))

    #### ---------------------- run scripts ----------------------
    def check_raw(self, old_fig=None):
        def nfft():
            self.nfft.commit()
            return self.nfft.get()

        def reset(fig): # Reset button in the figure; the figure is closed when the new one is ready
            if self.busy:
                self.status.set('Reset is not possible while another analysis is running')
                return
            try:
                self.check_raw(old_fig=fig)
            except GuiError as e:
                self.show_error(e)

        def plot(p, result):
            A, raw, notes = result
            if old_fig is not None: plt.close(old_fig)
            if len(p['ANALYSIS']['checkParameters']['sample_channels']) > scripts.MAX_CHECK:
                print(f'Only the first {scripts.MAX_CHECK} channels are plotted')
            scripts.RawDataFigure(A, raw, nfft, self.time.set, reset)
            self.show_notes(notes)
        self.run('check raw data', scripts.load_raw, plot)

    def check_cross(self):
        def plot(p, result):
            scripts.plot_cross_spectrogram(result[0])
            self.show_notes(result[1])
        self.run('cross power spectrogram', scripts.load_cross_spectrogram, plot)

    def run_correlation(self, pkind):
        def plot(p, result):
            scripts.plot_correlation(self.root, self.outputs, p, pkind, *result[:2])
            self.show_notes(result[2])
        self.run('correlation', lambda p: scripts.load_correlation(p, pkind), plot)

    def run_linear(self, pkind):
        def plot(p, result):
            scripts.plot_linear(self.root, self.outputs, p, pkind, *result[:2])
            self.show_notes(result[2])
        self.run('linear spectral analysis', lambda p: scripts.load_linear(p, pkind), plot)

    def run_bicoherence(self):
        def plot(p, result):
            scripts.plot_bicoherence(result[0])
            self.show_notes(result[1])
        self.run('bicoherence', scripts.load_bicoherence, plot)

    def run_stat(self, pkind):
        def plot(p, result):
            scripts.plot_stat(self.outputs, p, pkind, result[0])
            self.show_notes(result[1])
        self.run('statistical analysis', lambda p: scripts.load_stat(p, pkind), plot)


def main():
    parser = argparse.ArgumentParser(description='fluctana GUI')
    parser.add_argument('-dev', choices=scripts.DEVICES, default='KSTAR', help='device')
    parser.add_argument('-shot', type=int, default=23359, help='shot number')
    parser.add_argument('-trange', type=parse_number, nargs=2, metavar=('T1', 'T2'), help='analysis time window [s]')
    a = parser.parse_args()

    settings = initial_settings()
    settings['EXPERIMENT'].update(device=a.dev, shot=a.shot)
    if a.trange: settings['ANALYSIS']['basicParameters']['analysisTime'] = a.trange

    plt.ion() # figures do not block the GUI
    root = tk.Tk()
    FluctanaGUI(root, settings)
    root.mainloop()


if __name__ == '__main__':
    main()
