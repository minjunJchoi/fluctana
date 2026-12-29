#!/usr/bin/env python
"""WEST ECE / MHD analysis GUI : MHD-free (weak) ITB phases and mesoscopic transport events.

A window around west_ece_metrics.py (metrics) and west_quicklook.py (figures); data through
west_io.py (fluctana westdata : hdf5 file, or IMAS with imas_west on altair).

  left  : Shot (Load reads the data, Re-analyse only recomputes), parameters, the analysis windows
          (every quasi-stationary heating period >= 0.3 s, split at 1 s, with its ITB and MHD numbers;
          green bold = ITB and MHD quiet, orange = ITB with MHD, red = MHD active, grey = no Mirnov data;
          click a row : marked on the Timeline, click it again : drawn in the Window tab)
          and the events (click a row to draw it)
  right : Timeline   whole plasma : heating, q0 and shear at q = 2, Mirnov spectrogram (red dots = coherent peaks,
                     MHD), HFS R/L_Te max with the events as markers, Te with the FECE segments as an orange bar (fast ECE,
                     acquired in pieces) ; drag the mouse over it to draw that time range in the Window tab
          Window     heating, Mirnov spectrogram, ECE stack (FECE in the band of Parameters if it covers the whole
                     range, else SECE) with q surfaces and
                     events, as exp_west_avalanche.py ; judgement of the range (ITB, MHD free) saved to the log ;
                     drag the mouse over it to show the Te change of that range in the Event tab
          Event      one event : ECE stack +-50 ms, radial profile of the Te step, Mirnov rms before / after ;
                     or a range dragged in the Window tab : Te / Te(first 10 %) - 1 stack, radial profile of
                     mean(last 10 %) / mean(first 10 %) - 1, Mirnov rms (FECE if the Window figure used it) ;
                     judgement of the event or range (confirmed / rejected) saved to the log
          Summary    text summary (as west_quicklook.py)
          Log        judgements of this shot from data/ece_judgements.csv
Compare with fluctana's check_west_plasma_control.py and exp_west_avalanche.py.

usage
  python west_ece_gui.py
  python west_ece_gui.py --shot 65427
"""
import argparse
import csv
import datetime
import os
import queue
import threading
import tkinter as tk
import tkinter.font
from tkinter import filedialog, ttk

import numpy as np
import matplotlib
matplotlib.use('TkAgg')
from matplotlib.backends.backend_tkagg import FigureCanvasTkAgg, NavigationToolbar2Tk

import west_ece_metrics as em
import west_quicklook as ql

LOG_FILE = os.path.join(ql.BASE, 'data', 'ece_judgements.csv')
# mhd_thr : the MHD criterion, 'peak>=10' (coherent spectral peak; rows before 2026-11-27 : rms threshold x floor)
LOG_FIELDS = ('saved', 'shot', 'kind', 't0', 't1', 'event', 'itb', 'mhd_free', 'label', 'note', 'band_kHz', 'mhd_thr')
D = em.DEFAULTS
# (key, label, unit, default) ; band in kHz in the GUI
PARAMS = [('band_lo', 'Mirnov band from', 'kHz', D['band'][0] / 1e3), ('band_hi', 'to', 'kHz', D['band'][1] / 1e3),
          ('fece_lo', 'FECE band from', 'kHz', ql.FECE_BAND[0] / 1e3), ('fece_hi', 'to', 'kHz', ql.FECE_BAND[1] / 1e3),
          ('mode_peak', 'MHD: peak >=', 'x backgr.', D['mode_peak']), ('win_min', 'Window at least', 's', D['win_min']),
          ('jump_z', 'Jump: step / noise', '', D['jump_z']), ('jump_rel', 'Jump: relative', '', D['jump_rel']),
          ('jump_rise', 'Fast if rise <', 's', D['jump_rise']), ('win_len', 'Split windows at', 's', D['win_len'])]
# analysis-window classes (west_ece_metrics.window_metrics) : (tag, text colour, bold, legend)
WCLASS = (('cand', '#1a7f1a', True, 'ITB, MHD quiet'), ('itb_mhd', '#d97706', False, 'ITB with MHD'),
          ('mhd', '#c0392b', False, 'MHD active'), ('nomc', 'gray', False, 'no Mirnov data'))
EV_TYPES = ('MTE', 'INV', 'GLOBAL', 'ST')
MARGINS = {'Timeline': dict(left=0.07, right=0.91, top=0.96, bottom=0.05),
           'Window': dict(left=0.09, right=0.98, top=0.95, bottom=0.06),
           'Event': dict(left=0.07, right=0.97, top=0.90, bottom=0.08)}


class App:
    def __init__(self, root, shot=None):
        self.root = root
        self.bold = tk.font.nametofont('TkDefaultFont').copy()   # bold at the default size (a ('TkDefaultFont', n, 'bold')
        self.bold.configure(weight='bold')                       # tuple names a family Linux does not have)
        ttk.Style().configure('TLabelframe.Label', font=self.bold)   # section titles in bold
        root.title('WEST ECE / MHD analysis')
        root.geometry('1750x1080')
        self.d = self.r = None                # data (read_shot) and analysis (analyse)
        self.jobs = queue.Queue()
        self.busy = False
        self.views = {}
        self.sel = None                       # (t0, t1) dragged on the timeline
        self.cur_event = None
        self._span = {}                       # blue bands of the drag selections : {view name: [artists]}
        self.win_drawn = None                 # (t0, t1) of the figure in the Window tab
        self.win_fece = None                  # FECE traces of the Window figure (None : SECE), for a dragged range
        self._build_left()
        self._build_right()
        root.after(100, self._poll)
        if shot:
            self.shot_var.set(str(shot))
            self.load()

    # ------------------------------------------------------------- layout
    def _build_left(self):
        left = ttk.Frame(self.root, padding=4)
        left.pack(side='left', fill='y')
        f = ttk.LabelFrame(left, text='Shot', padding=6)
        f.pack(fill='x')
        self.shot_var, self.t0_var, self.t1_var = tk.StringVar(), tk.StringVar(), tk.StringVar()
        ttk.Label(f, text='Shot').grid(row=0, column=0, sticky='e')
        ttk.Entry(f, textvariable=self.shot_var, width=7).grid(row=0, column=1, sticky='w')
        ttk.Label(f, text='t from').grid(row=0, column=2, sticky='e', padx=(6, 0))
        ttk.Entry(f, textvariable=self.t0_var, width=5).grid(row=0, column=3)
        ttk.Label(f, text='to').grid(row=0, column=4)
        ttk.Entry(f, textvariable=self.t1_var, width=5).grid(row=0, column=5)
        ttk.Button(f, text='Load', command=self.load).grid(row=0, column=6, padx=(6, 0))
        self.cache = tk.IntVar(value=0)
        self.fece = tk.IntVar(value=1)
        ttk.Checkbutton(f, text='keep data (cache)', variable=self.cache).grid(row=1, column=0, columnspan=3, sticky='w')
        ttk.Checkbutton(f, text='FECE in Window if it covers', variable=self.fece).grid(row=1, column=3, columnspan=4, sticky='w')
        self.occ = tk.StringVar(value='1')
        ttk.Label(f, text='Equilibrium occurrence').grid(row=2, column=0, columnspan=3, sticky='w')
        ttk.Combobox(f, textvariable=self.occ, values=('1', '0'), state='readonly', width=3).grid(row=2, column=3, sticky='w')
        ttk.Label(f, text='1: NICE + polarimetry, 0: magnetics only', foreground='gray').grid(row=2, column=4, columnspan=3, sticky='w')
        ttk.Label(f, text='t range empty: whole plasma ; Mirnov: magnetics occurrence 1 ; '
                          'a new occurrence needs Load', foreground='gray', wraplength=560).grid(row=3, column=0, columnspan=7, sticky='w')

        p = ttk.LabelFrame(left, text='Parameters', padding=6)
        p.pack(fill='x', pady=4)
        self.pvars = {}
        for i, (k, lab, unit, val) in enumerate(PARAMS):
            r, c = divmod(i, 2)
            ttk.Label(p, text=lab).grid(row=r, column=3 * c, sticky='w', padx=(0 if c == 0 else 8, 2))
            v = tk.StringVar(value=f'{val:g}')
            ttk.Entry(p, textvariable=v, width=6, justify='right').grid(row=r, column=3 * c + 1)
            ttk.Label(p, text=unit, foreground='gray').grid(row=r, column=3 * c + 2, sticky='w')
            self.pvars[k] = v
        ttk.Button(p, text='Re-analyse (no new reading)', command=self.reanalyse).grid(
            row=len(PARAMS) // 2 + 1, column=0, columnspan=6, sticky='w', pady=(4, 0))

        w = ttk.LabelFrame(left, text='Analysis windows (click: mark on Timeline, click again: draw)', padding=4)
        w.pack(fill='both', expand=True)
        lg = ttk.Frame(w)
        lg.pack(anchor='w')
        for tag, col, bold, lab in WCLASS:
            tk.Label(lg, text=lab, fg=col, font=self.bold if bold else 'TkDefaultFont').pack(side='left', padx=(0, 8))
        ttk.Label(w, text='R/LTe, rho*T: mean of the max (HFS) ; ITB %: time in ITB periods ; MHD %: time with a '
                          'coherent mode (Mirnov spectral peak), its median frequency in kHz', foreground='gray',
                  wraplength=600).pack(anchor='w')
        cols = (('t0', 'from [s]', 56), ('t1', 'to [s]', 50), ('P', 'P [MW]', 50), ('RLT', 'R/LTe', 46), ('rhoT', 'rho*T', 52),
                ('itb', 'ITB %', 44), ('jump', 'jump', 60), ('mhd', 'MHD % (kHz)', 80),
                ('ST', 'ST', 30), ('MTE', 'MTE', 36), ('INV', 'INV', 32), ('GLOBAL', 'GLB', 34))
        self.wtree = self._tree(w, cols, 9)
        for tag, col, bold, _ in WCLASS:
            kw = dict(font=self.bold) if bold else {}
            self.wtree.tag_configure(tag, foreground=col, **kw)
        self.wtree.bind('<<TreeviewSelect>>', self._pick_window)          # first click : mark on the Timeline
        self.wtree.bind('<Button-1>', lambda e: setattr(self, '_wprev', self.wtree.selection()))
        self.wtree.bind('<ButtonRelease-1>', self._click_window)          # click on the marked row : Window

        e = ttk.LabelFrame(left, text='Events (click: details)', padding=4)
        e.pack(fill='both', expand=True, pady=4)
        fr = ttk.Frame(e)
        fr.pack(anchor='w')
        self.evshow = {}
        for t in EV_TYPES:
            self.evshow[t] = tk.IntVar(value=0 if t == 'ST' else 1)
            ttk.Checkbutton(fr, text=t, variable=self.evshow[t], command=self._fill_events).pack(side='left')
        self.only_win = tk.IntVar(value=0)
        ttk.Checkbutton(fr, text='in green windows only', variable=self.only_win, command=self._fill_events).pack(side='left', padx=6)
        cols = (('type', 'type', 54), ('t', 't [s]', 70), ('side', 'side', 40), ('size', 'drop/rise [%]', 92),
                ('mc', 'MC ratio', 60), ('label', 'judged', 70))
        self.etree = self._tree(e, cols, 12)
        self.etree.bind('<<TreeviewSelect>>', self._pick_event)

        b = ttk.Frame(left)
        b.pack(fill='x')
        ttk.Button(b, text='Save figure...', command=self.save_figure).pack(side='left')
        self.prog = ttk.Progressbar(b, mode='indeterminate', length=70)
        self.prog.pack(side='left', padx=6)
        self.status = ttk.Label(left, text='enter a shot and press Load', wraplength=470)
        self.status.pack(fill='x', pady=(4, 0))

    def _tree(self, parent, cols, height):
        f = ttk.Frame(parent)
        f.pack(fill='both', expand=True)
        tr = ttk.Treeview(f, columns=[c[0] for c in cols], show='headings', height=height, selectmode='browse')
        for k, lab, wd in cols:
            tr.heading(k, text=lab)
            tr.column(k, width=wd, anchor='e')
        sb = ttk.Scrollbar(f, command=tr.yview)
        tr.configure(yscrollcommand=sb.set)
        sb.pack(side='right', fill='y')
        tr.pack(side='left', fill='both', expand=True)
        return tr

    def _build_right(self):
        right = ttk.Frame(self.root, padding=4)
        right.pack(side='left', fill='both', expand=True)
        self.nb = ttk.Notebook(right)
        self.nb.pack(fill='both', expand=True)
        for name in ('Timeline', 'Window', 'Event'):
            tab = ttk.Frame(self.nb)
            self.nb.add(tab, text=name)
            if name == 'Window':
                self._window_bar(tab)
            if name == 'Event':
                self._event_bar(tab)
            f = ttk.Frame(tab)
            f.pack(fill='both', expand=True)
            ttk.Label(f, text='Load a shot', foreground='gray').pack(expand=True)
            self.views[name] = dict(frame=f, fig=None, canvas=None, bar=None)
        for name in ('Summary', 'Log'):
            tab = ttk.Frame(self.nb)
            self.nb.add(tab, text=name)
            txt = tk.Text(tab, font='TkFixedFont', wrap='none')
            sb = ttk.Scrollbar(tab, command=txt.yview)
            txt.configure(yscrollcommand=sb.set)
            sb.pack(side='right', fill='y')
            txt.pack(fill='both', expand=True)
            setattr(self, 'summary_text' if name == 'Summary' else 'log_text', txt)

    def _judge_widgets(self, bar, fields):
        """Radio button groups (name, var, choices) and a note entry; returns the note variable."""
        for name, var, choices in fields:
            ttk.Label(bar, text=name).pack(side='left', padx=(10, 2))
            for c in choices:
                ttk.Radiobutton(bar, text=c, variable=var, value=c).pack(side='left')
        ttk.Label(bar, text='note').pack(side='left', padx=(10, 2))
        note = tk.StringVar()
        ttk.Entry(bar, textvariable=note, width=28).pack(side='left')
        return note

    def _window_bar(self, tab):
        bar = ttk.Frame(tab, padding=(4, 4))
        bar.pack(side='top', fill='x')
        self.w0, self.w1 = tk.StringVar(), tk.StringVar()
        ttk.Label(bar, text='t').pack(side='left')
        ttk.Entry(bar, textvariable=self.w0, width=7).pack(side='left')
        ttk.Label(bar, text='-').pack(side='left')
        ttk.Entry(bar, textvariable=self.w1, width=7).pack(side='left')
        ttk.Label(bar, text='  ECE 1 % =').pack(side='left')
        self.scale = tk.StringVar(value='0.4')
        sc = ttk.Entry(bar, textvariable=self.scale, width=5, justify='right')
        sc.pack(side='left')
        sc.bind('<Return>', lambda e: self.draw_window())
        ttk.Label(bar, text='cm').pack(side='left')
        ttk.Button(bar, text='Draw', command=self.draw_window).pack(side='left', padx=4)
        ttk.Label(bar, text='drag over the figure : Te change of that range in the Event tab',
                  foreground='gray').pack(side='left', padx=8)
        jb = ttk.Frame(tab, padding=(4, 0, 4, 4))              # second row : judgement of the window
        jb.pack(side='top', fill='x')
        self.j_itb, self.j_mhd = tk.StringVar(value='?'), tk.StringVar(value='?')
        self.w_note = self._judge_widgets(jb, (('ITB', self.j_itb, ('yes', 'no', '?')),
                                               ('MHD free', self.j_mhd, ('yes', 'no', '?'))))
        ttk.Button(jb, text='Save judgement', command=self.save_window_judgement).pack(side='left', padx=6)

    def _event_bar(self, tab):
        bar = ttk.Frame(tab, padding=(4, 4))
        bar.pack(side='top', fill='x')
        self.ev_label = ttk.Label(bar, text='no event selected', width=34)
        self.ev_label.pack(side='left')
        jb = ttk.Frame(tab, padding=(4, 0, 4, 4))              # second row : judgement of the event
        jb.pack(side='top', fill='x')
        self.j_ev = tk.StringVar(value='?')
        self.e_note = self._judge_widgets(jb, (('event', self.j_ev, ('confirmed', 'rejected', '?')),))
        ttk.Button(jb, text='Save judgement', command=self.save_event_judgement).pack(side='left', padx=6)

    # ------------------------------------------------------------- parameters
    def params(self):
        """Analysis parameters from the fields (ValueError for a bad field)."""
        v = {}
        for k, *_ in PARAMS:
            try:
                x = float(self.pvars[k].get())
            except ValueError:
                raise ValueError(f'parameter {k}: not a number')
            lo = k in ('band_lo', 'fece_lo')
            if not np.isfinite(x) or (x < 0 if lo else x <= 0):
                raise ValueError(f"parameter {k}: must be {'>= 0' if lo else '> 0'}")
            v[k] = x
        if v['band_lo'] >= v['band_hi']:
            raise ValueError('Mirnov band: from must be below to')
        if v['fece_lo'] >= v['fece_hi'] or v['fece_hi'] > 200:
            raise ValueError('FECE band: from must be below to, and to <= 200 kHz (sampled at 1 MHz)')
        p = dict(D)
        p.update({k: v[k] for k in v if not k.startswith(('band', 'fece'))})
        p['band'] = (v['band_lo'] * 1e3, v['band_hi'] * 1e3)
        p['fece_band'] = (v['fece_lo'] * 1e3, v['fece_hi'] * 1e3)   # Window figure only (no Re-analyse needed)
        return p

    def ece_scale(self):
        """cm per 1 % of Te/base - 1 for the ECE traces (Window and Event figures)."""
        try:
            x = float(self.scale.get())
        except ValueError:
            raise ValueError('ECE scale: not a number')
        if not np.isfinite(x) or x <= 0:
            raise ValueError('ECE scale: must be > 0')
        return x

    def trange(self):
        a, b = self.t0_var.get().strip(), self.t1_var.get().strip()
        if not a and not b:
            return None
        try:
            tr = (float(a) if a else -1.0, float(b) if b else 1e4)
        except ValueError:
            raise ValueError('t range: numbers or empty')
        if not tr[1] > tr[0]:
            raise ValueError('t range: "to" must be after "from"')
        return tr

    # ------------------------------------------------------------- jobs
    def set_status(self, txt):
        self.status.configure(text=txt)

    def _start(self, txt, target):
        if self.busy:
            self.set_status('busy, wait for the current job')
            return
        self.busy = True
        import gc
        gc.collect()          # free Tk objects in the main thread, not in the worker
        self.prog.start(12)
        self.set_status(txt)
        threading.Thread(target=target, daemon=True).start()

    def load(self):
        try:
            shot = int(self.shot_var.get())
            p, tr = self.params(), self.trange()
        except ValueError as e:
            self.set_status(str(e) if 'invalid literal' not in str(e) else 'Shot must be a number')
            return
        cache, occ = bool(self.cache.get()), int(self.occ.get())

        def job():
            try:
                d = ql.load(shot, cache, p['mc'], occ)
                r = em.analyse(d, p, tr)
                fig, _ = ql.fig_timeline(d, r, fig=ql.new_figure((15, 12)))
                self.jobs.put(('analysed', d, r, fig, 'loaded'))
            except Exception as e:
                import traceback
                self.jobs.put(('error', f'load failed: {type(e).__name__}: {e}', traceback.format_exc()))
        self._start(f'reading #{shot} (IMAS on altair can take a while) ...', job)

    def reanalyse(self):
        if self.d is None:
            self.set_status('load a shot first')
            return
        try:
            p, tr = self.params(), self.trange()
        except ValueError as e:
            self.set_status(str(e))
            return
        d = self.d

        def job():
            try:
                r = em.analyse(d, p, tr)
                fig, _ = ql.fig_timeline(d, r, fig=ql.new_figure((15, 12)))
                self.jobs.put(('analysed', d, r, fig, 're-analysed'))
            except Exception as e:
                import traceback
                self.jobs.put(('error', f'analysis failed: {type(e).__name__}: {e}', traceback.format_exc()))
        self._start('analysing ...', job)

    def draw_window(self, tr=None):
        if self.r is None or self.r['E'] is None:
            self.set_status('load a shot with SECE data first')
            return
        if self.busy:
            self.set_status('busy, wait for the current job')
            return
        try:
            tr = tr or (float(self.w0.get()), float(self.w1.get()))
        except ValueError:
            self.set_status('window: t from and to must be numbers')
            return
        if not tr[1] - tr[0] > 0.005:
            self.set_status('window: the range must be longer than 5 ms')
            return
        if tr[1] - tr[0] > 3.0:
            tr = (tr[0], tr[0] + 3.0)
        try:
            scale = self.ece_scale()
            band = self.params()['fece_band']
        except ValueError as e:
            self.set_status(str(e))
            return
        d, r, fece = self.d, self.r, 'auto' if self.fece.get() else 'off'

        def job():
            try:
                fig = ql.new_figure((12, 11))
                S = ql.fig_window(d, r, tr, fece=fece, fig=fig, scale=scale, fece_band=band)
                self.jobs.put(('window', fig, tr, S, d['shot']))
            except Exception as e:
                import traceback
                self.jobs.put(('error', f'window failed: {type(e).__name__}: {e}', traceback.format_exc()))
        self._start(f'drawing {tr[0]:.3f}-{tr[1]:.3f} s' + (' (reading FECE)' if fece == 'auto' else '') + ' ...', job)

    def _poll(self):
        try:
            while True:
                try:
                    item = self.jobs.get_nowait()
                except queue.Empty:
                    break
                self.busy = False
                self.prog.stop()
                try:
                    self._handle(*item)
                except Exception as e:
                    import traceback
                    self.set_status(f'{type(e).__name__}: {e}  (details in the Summary tab)')
                    self.summary_text.insert('end', '\n' + traceback.format_exc())
        finally:
            self.root.after(100, self._poll)

    def _handle(self, kind, *data):
        if kind == 'analysed':
            d, r, fig, how = data
            if how == 'loaded':                   # a new read : nothing of the previous shot may be judged
                self._clear_view('Window')
                self._clear_view('Event')
                self.cur_event = None
                self.win_drawn = None
                self.win_fece = None
                self.ev_label.configure(text='no event selected')
                self.w0.set('')
                self.w1.set('')
            self.d, self.r = d, r
            self._show('Timeline', fig)
            self._fill_windows()
            self._fill_events()
            self.summary_text.delete('1.0', 'end')
            self.summary_text.insert('end', ql.summary(d, r, []))
            self._fill_log()
            self.nb.select(0)
            nb = sum(j['bifurcation'] for j in r['jumps'])
            nc = sum(w['cls'] == 'cand' for w in r['awin'])
            eqo = d['eq']['occ'] if d.get('eq') is not None else None
            cache = f"; cache {d['cache']}" + (f" (read {d.get('read_at', '?')})" if d['cache'] == 'reused' else '') \
                if d.get('cache') else ''
            self.set_status(f"#{d['shot']} {how} (EQ_{eqo}{cache}): {len(r['jumps'])} gradient jumps "
                            f"({nb} bifurcation candidates), {len(r['awin'])} analysis windows ({nc} ITB and MHD quiet), "
                            f"{sum(e['type'] == 'MTE' for e in r['events'])} MTE"
                            + (f"  ({'; '.join(r['notes'])})" if r['notes'] else ''))
        elif kind == 'window':
            fig, tr, S, shot = data
            if self.d is None or shot != self.d['shot']:
                return                            # drawn for a shot that is no longer loaded
            self._show('Window', fig)
            self.win_drawn = tr
            self.win_fece = S if S['name'] == 'FECE' else None
            name = f"FECE {S['band'][0] / 1e3:g}-{S['band'][1] / 1e3:g} kHz" if self.win_fece else 'SECE'
            self.w0.set(f'{tr[0]:.3f}')
            self.w1.set(f'{tr[1]:.3f}')
            self.nb.select(1)
            self.j_itb.set('?')
            self.j_mhd.set('?')
            self.w_note.set('')
            self.set_status(f'window {tr[0]:.3f}-{tr[1]:.3f} s drawn with {name}'
                            + ('  (limited to 3 s)' if tr[1] - tr[0] > 2.999 else ''))
        elif kind == 'error':
            self.set_status(data[0])
            if len(data) > 1:
                self.summary_text.insert('end', '\n' + data[1])

    # ------------------------------------------------------------- figures
    def _clear_view(self, name):
        v = self.views[name]
        for child in v['frame'].winfo_children():
            child.destroy()
        ttk.Label(v['frame'], text='Load a shot' if self.d is None else 'nothing drawn for this shot yet',
                  foreground='gray').pack(expand=True)
        v.update(fig=None, canvas=None, bar=None)

    def _show(self, name, fig):
        v = self.views[name]
        for child in v['frame'].winfo_children():
            child.destroy()
        fig.subplots_adjust(**MARGINS[name])
        canvas = FigureCanvasTkAgg(fig, master=v['frame'])
        bar = NavigationToolbar2Tk(canvas, v['frame'], pack_toolbar=False)
        bar.update()
        bar.pack(side='bottom', fill='x')
        canvas.get_tk_widget().pack(fill='both', expand=True)
        canvas.draw()
        v.update(fig=fig, canvas=canvas, bar=bar)
        if name in ('Timeline', 'Window'):                 # drag : Timeline -> Window tab, Window -> Event tab
            canvas.mpl_connect('button_press_event', lambda e, n=name: self._drag_press(n, e))
            canvas.mpl_connect('button_release_event', lambda e, n=name: self._drag_release(n, e))
            self._span[name] = []

    def _drag_press(self, name, event):
        bar = self.views[name]['bar']
        self._press = None if (event.inaxes is None or (bar is not None and bar.mode)) else (name, event.xdata)

    def _drag_release(self, name, event):
        press, self._press = getattr(self, '_press', None), None
        if press is None or press[0] != name or event.xdata is None:
            return
        x0 = press[1]
        a, b = sorted((x0, event.xdata))
        if name == 'Window':
            if b - a < 0.002:
                self.set_status(f't = {x0:.4f} s (drag over a time range to show its Te change in the Event tab)')
                return
            self._mark(name, a, b)
            self.show_event(dict(type='RANGE', t=a, t0=a, t1=b, ece='FECE' if self.win_fece is not None else 'SECE'))
            return
        if b - a < 0.005:
            self.set_status(f't = {x0:.3f} s (drag over a time range to draw it in the Window tab)')
            return
        if self.busy:
            self.set_status('busy, wait for the current job')
            return
        self._mark(name, a, b)
        self.draw_window((a, b))

    def _mark(self, name, a, b):
        """Blue band over [a, b] on the Timeline (or Window) panels (replaces the previous one)."""
        v = self.views[name]
        if v['fig'] is None:
            return
        for sp in self._span.get(name, []):
            sp.remove()
        nax = 5 if name == 'Timeline' else 3
        self._span[name] = [ax.axvspan(a, b, color='tab:blue', alpha=0.2, zorder=5) for ax in v['fig'].axes[:nax]]
        v['canvas'].draw_idle()

    def show_event(self, e):
        """An event of the list, or a range dragged in the Window tab (type 'RANGE', t0 - t1)."""
        if self.r is None or self.r['E'] is None:
            self.set_status('load a shot with SECE data first')
            return
        fig = ql.new_figure((14, 9))
        try:
            scale = self.ece_scale()
        except ValueError as err:
            self.set_status(str(err))
            return
        try:
            if e['type'] == 'RANGE':
                ql.fig_range(self.d, self.r, (e['t0'], e['t1']), fig=fig, scale=scale,   # the ECE of the Window
                             E=self.win_fece if e['ece'] == 'FECE' else None)
            else:
                ql.fig_event(self.d, self.r, e, fig=fig, scale=scale)
        except ValueError as err:                 # range outside the SECE data or too short
            self.set_status(str(err))
            return
        except Exception as err:
            import traceback
            self.set_status(f'event figure failed: {type(err).__name__}: {err}  (details in the Summary tab)')
            self.summary_text.insert('end', '\n' + traceback.format_exc())
            return
        self._show('Event', fig)
        self.cur_event = e
        self.ev_label.configure(text=f"range {e['t0']:.4f}-{e['t1']:.4f} s ({e['ece']})" if e['type'] == 'RANGE'
                                else f"{e['type']} at {e['t']:.4f} s")
        self.j_ev.set('?')
        self.e_note.set('')
        self.nb.select(2)

    def save_figure(self):
        name = self.nb.tab(self.nb.select(), 'text')
        v = self.views.get(name)
        if not v or v['fig'] is None:
            self.set_status('nothing to save in this tab')
            return
        shot = self.d['shot'] if self.d else 0
        out = os.path.join(ql.BASE, 'figs', 'quicklook', str(shot))
        os.makedirs(out, exist_ok=True)
        default = {'Timeline': f'timeline_{shot}_gui.png', 'Window': f'window_{shot}_{self.w0.get()}-{self.w1.get()}_gui.png',
                   'Event': (f'event_{shot}_gui.png' if not self.cur_event else
                             f"range_{shot}_{self.cur_event['t0']:.4f}-{self.cur_event['t1']:.4f}_gui.png"
                             if self.cur_event['type'] == 'RANGE' else
                             f"event_{shot}_{self.cur_event['t']:.4f}_gui.png")}[name]
        fn = filedialog.asksaveasfilename(initialdir=out, initialfile=default, defaultextension='.png')
        if fn:
            try:
                v['fig'].savefig(fn, dpi=110, bbox_inches='tight')
                self.set_status(f'saved {fn}')
            except Exception as e:
                self.set_status(f'not saved: {e}')

    # ------------------------------------------------------------- lists
    def _fill_windows(self):
        self.wtree.delete(*self.wtree.get_children())

        def f(x, fmt, scale=1.0):
            return '' if x is None or not np.isfinite(x) else fmt.format(x * scale)
        for k, w in enumerate(self.r['awin']):
            self.wtree.insert('', 'end', iid=str(k), tags=(w['cls'],) if w['cls'] else (), values=(
                f"{w['t0']:.2f}", f"{w['t1']:.2f}", f(w['P'], '{:.2f}'), f(w['RLT'], '{:.1f}'),
                f(w['rhoT'], '{:.4f}'), f(w['itb'], '{:.0f}', 100), w['jump'],
                ql.mode_text(w),
                w['ST'], w['MTE'], w['INV'], w['GLOBAL']))

    def _pick_window(self, event=None):
        """A newly selected row (click or arrow keys) is marked on the Timeline."""
        sel = self.wtree.selection()
        if sel and self.r is not None:
            w = self.r['awin'][int(sel[0])]
            self._mark('Timeline', w['t0'], w['t1'])
            self.nb.select(0)
            self.set_status(f"window {w['t0']:.2f}-{w['t1']:.2f} s marked on the Timeline; click the row again to draw it")

    def _click_window(self, event):
        """A click on the row that was already selected draws it in the Window tab."""
        row = self.wtree.identify_row(event.y)
        if row and self.r is not None and row in getattr(self, '_wprev', ()):
            w = self.r['awin'][int(row)]
            self.draw_window((w['t0'], min(w['t1'], w['t0'] + 3.0)))

    def _judged(self):
        """{round(t, 4): label} of the events judged for this shot."""
        out = {}
        for row in self._log_rows():
            if row['kind'] == 'event':
                try:
                    out[round(float(row['t0']), 4)] = row['label']
                except ValueError:
                    pass
        return out

    def _fill_events(self):
        self.etree.delete(*self.etree.get_children())
        if self.r is None:
            return
        judged = self._judged()
        wins = [(w['t0'], w['t1']) for w in self.r['awin'] if w['cls'] == 'cand']   # ITB, MHD quiet
        self._evlist = []
        for e in self.r['events']:
            if not self.evshow[e['type']].get():
                continue
            if self.only_win.get() and not any(a <= e['t'] <= b for a, b in wins):
                continue
            size = (f"{e['drop']:+.1f}/{e['rise']:+.1f}" if e['type'] == 'MTE' else
                    f"{e['center']:+.1f} (center)" if e['type'] == 'INV' else
                    f"{e['mean']:+.1f} (mean)" if e['type'] == 'GLOBAL' else '')
            mc = e.get('mc_ratio')
            self.etree.insert('', 'end', iid=str(len(self._evlist)),
                              values=(e['type'], f"{e['t']:.4f}", e.get('side', ''), size,
                                      '' if mc is None else f'{mc:.2f}', judged.get(round(e['t'], 4), '')))
            self._evlist.append(e)

    def _pick_event(self, event=None):
        sel = self.etree.selection()
        if sel:
            self.show_event(self._evlist[int(sel[0])])

    # ------------------------------------------------------------- judgements
    def _log_rows(self):
        if self.d is None or not os.path.exists(LOG_FILE):
            return []
        try:
            with open(LOG_FILE, newline='') as fh:
                return [row for row in csv.DictReader(fh) if row.get('shot') == str(self.d['shot'])]
        except (OSError, csv.Error):
            return []

    def _append_log(self, row):
        """Append a judgement to LOG_FILE; False (and a status message) if it could not be written."""
        p = self.r['params']
        row.update(saved=datetime.datetime.now().isoformat(timespec='seconds'), shot=self.d['shot'],
                   band_kHz=f"{p['band'][0] / 1e3:g}-{p['band'][1] / 1e3:g}", mhd_thr=f"peak>={p['mode_peak']:g}")
        try:
            os.makedirs(os.path.dirname(LOG_FILE), exist_ok=True)
            new = not os.path.exists(LOG_FILE) or os.path.getsize(LOG_FILE) == 0
            with open(LOG_FILE, 'a', newline='') as fh:
                w = csv.DictWriter(fh, fieldnames=LOG_FIELDS)
                if new:
                    w.writeheader()
                w.writerow({k: row.get(k, '') for k in LOG_FIELDS})
        except OSError as e:
            self.set_status(f'judgement NOT saved ({LOG_FILE}): {e}')
            return False
        self._fill_log()
        return True

    def _fill_log(self):
        self.log_text.delete('1.0', 'end')
        rows = self._log_rows()
        self.log_text.insert('end', f'{LOG_FILE}\n{len(rows)} judgement(s) of #{self.d["shot"] if self.d else "-"}\n\n')
        for row in rows:
            self.log_text.insert('end', '  '.join(f'{k}={row[k]}' for k in LOG_FIELDS if row.get(k)) + '\n')

    def save_window_judgement(self):
        tr = self.win_drawn                       # the range of the figure shown, not the (editable) fields
        if self.r is None or self.views['Window']['fig'] is None or tr is None:
            self.set_status('draw a window first')
            return
        t0, t1 = f'{tr[0]:.3f}', f'{tr[1]:.3f}'
        if self._append_log(dict(kind='window', t0=t0, t1=t1, itb=self.j_itb.get(),
                                 mhd_free=self.j_mhd.get(), note=self.w_note.get())):
            self.set_status(f"#{self.d['shot']} window {t0}-{t1} s judged (ITB {self.j_itb.get()}, "
                            f"MHD free {self.j_mhd.get()})")

    def save_event_judgement(self):
        e = self.cur_event
        if e is None or self.views['Event']['fig'] is None:
            self.set_status('select an event first')
            return
        if e['type'] == 'RANGE':                  # kind 'range' : not matched to the events of the list
            row = dict(kind='range', t0=f"{e['t0']:.4f}", t1=f"{e['t1']:.4f}", event=f"RANGE {e['ece']}")
            what = f"range {e['t0']:.4f}-{e['t1']:.4f} s ({e['ece']})"
        else:
            row = dict(kind='event', t0=f"{e['t']:.4f}", event=e['type'])
            what = f"{e['type']} at {e['t']:.4f} s"
        if self._append_log(dict(row, label=self.j_ev.get(), note=self.e_note.get())):
            self._fill_events()
            self.set_status(f"#{self.d['shot']} {what} judged {self.j_ev.get()}")


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument('--shot', type=int, default=None)
    a = ap.parse_args()
    root = tk.Tk()
    App(root, a.shot)
    root.mainloop()


if __name__ == '__main__':
    main()
