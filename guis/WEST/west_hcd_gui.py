#!/usr/bin/env python
"""WEST heating / current drive planner (GUI).

A window around west_hcd_location.py and west_bt_ip_map.py:
  left  : parameters, in three tabs
          Experiment : what the experiment sets : operating point (Bt, Ip), equilibrium, q, ne and
                       Te profiles, LH n|| and power, EC power and angles, IC frequency and power
                       (+ a live preview of the profiles)
          Machine    : fixed by the hardware or the models : LH frequency, grill and model, EC source,
                       mirror and absorption model, IC harmonic and model
          Map        : Bt-Ip scan range, EC target, error budget
  right : Shot (time traces, q / Te profiles and equilibrium of the reference shot; click a
          trace to choose the time), Bt-Ip map (with a colour menu), profiles at (Bt, Ip),
          ECE distribution along the matched line, log (the text output of both tools)
  '?'   : help page of each group (west_hcd_help.py)
A launcher with power 0 (LH1, LH2, EC, IC) is left out of the calculations.

A reference shot gives the profiles (q, Te fit, ECE channels) and the starting values;
fields that differ from the shot values are shaded yellow. 'Reset' restores the loaded values;
'Load' always reads the data again (IMAS may have been updated), replaces the values the shot
gives and keeps the other fields (planning inputs) as they are.
'Save as default' stores the values of all fields in west_hcd_defaults.json (next to this file);
they are the start-up values and fill the fields that a shot does not give.

usage
  python west_hcd_gui.py
  python west_hcd_gui.py --shot 63702 --time 8
"""
import argparse
import contextlib
import datetime
import io
import json
import os
import queue
import threading
import tkinter as tk
import tkinter.font
from dataclasses import replace
from tkinter import filedialog, messagebox, ttk

import numpy as np
import matplotlib
matplotlib.use('TkAgg')
import matplotlib.font_manager
import matplotlib.text
import matplotlib.colors
from matplotlib.backends.backend_agg import FigureCanvasAgg
from matplotlib.backends.backend_tkagg import FigureCanvasTkAgg, NavigationToolbar2Tk
from matplotlib.figure import Figure

import west_hcd_location as w
import west_bt_ip_map as m
import west_shot_overview as so
from west_hcd_help import HELP

FIGDIR = os.path.join(os.path.dirname(os.path.abspath(__file__)), 'figs', 'eitb')
CHANGED = '#fff3b0'     # background of a field that differs from the shot value
BAD = '#ffb3b3'         # background of a field that cannot be read
PLAN = '#e6e6e6'        # background of a default value (a field the shot does not give)
GUI_DEFAULTS = dict(ec_tor=15.0, ec_pol=-10.0)   # built-in GUI starting values (Params defaults otherwise)
DEFAULTS_FILE = os.path.join(os.path.dirname(os.path.abspath(__file__)), 'west_hcd_defaults.json')
SAVED_KEYS = ('ec_refract',)                      # saved Params values that are not entry fields


def read_saved_defaults():
    """(Params values, map-tab texts) saved with 'Save as default' ; empty without the file."""
    try:
        with open(DEFAULTS_FILE) as fh:
            d = json.load(fh)
    except FileNotFoundError:
        return {}, {}
    except (OSError, ValueError) as e:
        print(f'[west_hcd_gui] {DEFAULTS_FILE} not read ({e}); built-in defaults used')
        return {}, {}
    if not isinstance(d, dict):
        print(f'[west_hcd_gui] {DEFAULTS_FILE}: not a JSON object; built-in defaults used')
        return {}, {}
    ref = w.Params()
    pv = {}
    params = d.get('params', {})
    for k, v in (params.items() if isinstance(params, dict) else ()):
        if hasattr(ref, k) and k != 'prof':
            try:
                x = float(v)
                if np.isfinite(x) and (not isinstance(getattr(ref, k), int) or x.is_integer()):
                    pv[k] = type(getattr(ref, k))(x)
            except (TypeError, ValueError, OverflowError):
                pass
    mp = d.get('map', {})
    return pv, ({k: str(v) for k, v in mp.items()} if isinstance(mp, dict) else {})
# fields that must be > 0 (a zero divides somewhere in the models)
POSITIVE = ('bt', 'ip', 'raxis', 'a', 'kappa', 'amain', 'nbar', 'te0', 'te_edge', 'flh', 'lh_rant', 'lh_celd',
            'lh_cap', 'lh_lambda', 'fec', 'ec_harm', 'ec_rl', 'ec_u', 'fic', 'ic_harm', 'q0')
FONT_SCALE = 1.25                                  # figure fonts in the window, relative to the saved-file version


def enlarge(fig, k=FONT_SCALE, legends=True):
    """Scale every font of a figure (titles, labels, legends, table, tick labels) by k and lay it out again.
    legends=False keeps the legend size (figures whose legends sit in a fixed head room)."""
    ticks = set()
    if not legends:
        for ax in fig.axes:
            if ax.get_legend() is not None:
                ticks.update(id(t) for t in ax.get_legend().get_texts())
    for ax in fig.axes:
        for axis, name in ((ax.xaxis, 'x'), (ax.yaxis, 'y')):
            labs = axis.get_ticklabels()
            ticks.update(id(t) for t in labs)
            size = labs[0].get_fontsize() if labs else matplotlib.rcParams['xtick.labelsize']
            ax.tick_params(axis=name, labelsize=float(matplotlib.font_manager.FontProperties(size=size).get_size()) * k)
    for t in fig.findobj(matplotlib.text.Text):
        if id(t) not in ticks:
            t.set_fontsize(t.get_fontsize() * k)
    relayout(fig)


def relayout(fig):
    if getattr(fig, '_fixed_margins', False):    # profiles figure : twin axes, tight_layout does not apply
        fig.subplots_adjust(left=0.06, right=0.95, top=0.95, bottom=0.07)   # panel gaps : set in make_figure
        return
    import warnings
    with warnings.catch_warnings():
        warnings.simplefilter('ignore')          # twin axes / table : 'not compatible with tight_layout'
        try:
            fig.tight_layout()
        except Exception:
            pass
    m.align_table(fig)

# ----------------------------------------------------------------- field layout
# (Params name, label, unit) ; the type comes from west_hcd_location.Params
# Experiment tab : what the experiment sets
EQUILIBRIUM = [('bt', 'Bt (R = 2.5 m)', 'T'), ('ip', 'Ip', 'MA'), ('raxis', 'R axis', 'm'), ('a', 'Minor r. a', 'm'),
               ('kappa', 'Elongation', ''), ('amain', 'Ion mass', 'amu')]
NE_TE = ([('nbar', 'nbar', '1e19 m-3'), ('alpha_n', 'alpha_n', ''), ('ne_edge_frac', 'edge f', '')],   # left : ne
         [('te0', 'Te0', 'keV'), ('alpha_t', 'alpha_T', ''), ('te_edge', 'Te edge', 'keV')])          # right : Te
LH_LAUNCH = [('plh', 'Power', 'MW'), ('npar', 'n|| launched', '')]
EC_EXP = [('pec', 'P in plasma', 'MW'), ('ec_tor', 'Toroidal', 'deg'), ('ec_pol', 'Poloidal', 'deg')]
IC_EXP = [('fic', 'Frequency', 'MHz'), ('pic', 'Power', 'MW')]
# Machine tab : fixed by the hardware or the models (the EC pulse length stays at the Params default)
LH_COMMON = [('flh', 'Frequency', 'GHz'), ('lh_rant', 'Grill radius', 'm')]
LH_MODEL = [('lh_celd', 'ELD c', ''), ('lh_cap', 'n|| cap', ''),
            ('lh_lambda', 'Abs. length', 'rho'), ('lh_eta', 'CD eff.', '1e19'),
            ('lh_sigma', 'Spectrum width', ''), ('lh_dacc', 'Acc. margin', '')]
EC_GROUPS = [
    ('Source (gyrotron)', [('fec', 'Frequency', 'GHz'), ('ec_harm', 'Harmonic', '')]),
    ('Launcher (equatorial mirror)', [('ec_rl', 'Mirror R', 'm'), ('ec_zl', 'Mirror Z', 'm')]),
    ('Absorption / current drive', [('ec_u', 'v||/v_te', ''), ('ec_zeta0', 'zeta0 (CD)', '')]),
]
IC_MACHINE = [('ic_harm', 'Harmonic', ''), ('ic_kpar', 'k|| dipole', '1/m'), ('ic_tmin', 'Tail energy', 'keV')]
# map options : (attribute of the west_bt_ip_map namespace, label, unit, kind)
MAP_GROUPS = [
    ('Scan range', 'scan', [('bt_lo', 'Bt from', 'T', float), ('bt_hi', 'Bt to', 'T', float),
                    ('ip_lo', 'Ip from', 'MA', float), ('ip_hi', 'Ip to', 'MA', float)]),
    ('EC target and ECE', 'target', [('offset', 'EC inside q=2 by', 'cm', float), ('bt_points', 'Selected Bt values', 'T', 'list'),
                           ('cover', 'ECE coverage around q=2', 'cm', float), ('inside', 'Extra line inside', 'cm (0: off)', float)]),
    ('Error budget', 'error', [('dr_axis', 'Plasma R position', '+- cm', float), ('dz_axis', 'Plasma Z position', '+- cm', float),
                      ('q2_err', 'q=2 radius (q model)', '+- cm', float), ('u_lo', 'Doppler u from', '', float),
                      ('u_hi', 'Doppler u to', '', float)]),
]


class ScrollFrame(ttk.Frame):
    """A vertically scrollable frame (the content goes into .inner)."""

    def __init__(self, parent, width=420):
        super().__init__(parent)
        self.canvas = tk.Canvas(self, width=width, highlightthickness=0)
        sb = ttk.Scrollbar(self, orient='vertical', command=self.canvas.yview)
        self.inner = ttk.Frame(self.canvas)
        self.inner.bind('<Configure>', lambda e: self.canvas.configure(scrollregion=self.canvas.bbox('all')))
        win = self.canvas.create_window((0, 0), window=self.inner, anchor='nw')
        self.canvas.bind('<Configure>', lambda e: self.canvas.itemconfigure(win, width=e.width))
        self.canvas.configure(yscrollcommand=sb.set)
        self.canvas.pack(side='left', fill='both', expand=True)
        self.sb = sb
        self.inner.bind('<Configure>', lambda e: (self.canvas.configure(scrollregion=self.canvas.bbox('all')),
                                                  self._scrollbar()), add='+')

    def _scrollbar(self):
        """Show the scroll bar only when the content is taller than the visible part."""
        need = self.inner.winfo_reqheight() > self.canvas.winfo_height() + 2
        if need and not self.sb.winfo_ismapped():
            self.sb.pack(side='right', fill='y')
        elif not need and self.sb.winfo_ismapped():
            self.sb.pack_forget()
        self.canvas.bind('<Enter>', lambda e: self.canvas.bind_all('<MouseWheel>', self._wheel))
        self.canvas.bind('<Leave>', lambda e: self.canvas.unbind_all('<MouseWheel>'))

    def _wheel(self, e):
        self.canvas.yview_scroll(int(-e.delta if abs(e.delta) < 10 else -e.delta / 120), 'units')


class App:
    def __init__(self, root, shot=None, time=None):
        self.root = root
        self.bold = tk.font.nametofont('TkDefaultFont').copy()   # bold at the default size (a ('TkDefaultFont', n, 'bold')
        self.bold.configure(weight='bold')                       # tuple names a family Linux does not have)
        root.title('WEST HCD planner')
        root.geometry('1800x1100')
        saved, self.saved_map = read_saved_defaults()
        self.defaults = replace(w.Params(), **{**GUI_DEFAULTS, **saved})
        self.last = None                      # (compute() result, options, Params) of the last map
        self.ov = None                        # shot overview (Shot tab)
        self.ov_cache = {}                    # shot -> overview data (read once)
        self.ov_shots = []                    # shots drawn in the Shot tab
        self.sort_col, self.sort_rev = None, False
        self.help_windows = {}
        self.shot_base = None                 # Params from the reference shot
        self.vars = {}                        # Params name -> StringVar
        self.entries = {}                     # Params name -> Entry
        self.map_vars, self.map_entries = {}, {}
        self.jobs = queue.Queue()
        self.busy = False

        self._build_left()
        self._build_right()
        self._fill(self.defaults)
        self._fill_map_defaults()
        self._fit_window()
        root.after(100, self._poll)
        if shot:
            self.shot_var.set(str(shot))
            self.time_var.set(str(time))
            self.load_shot()

    # ------------------------------------------------------------- layout
    def _build_left(self):
        left = self.left = ttk.Frame(self.root, padding=4)
        left.pack(side='left', fill='y')

        ref = self._lframe(left, 'Reference shot (profiles, q, ECE channels)', 'shot', bold=True, labelanchor='n', padding=6)
        ref.pack(fill='x', pady=(0, 4))
        self.ref_frame = ref
        self.shot_var, self.time_var, self.dt_var = tk.StringVar(), tk.StringVar(value='8'), tk.StringVar(value='0.25')
        for c, (lab, var, wd) in enumerate((('Shot', self.shot_var, 6), ('t [s]', self.time_var, 4), ('+-dt', self.dt_var, 4))):
            ttk.Label(ref, text=lab).grid(row=0, column=2 * c, sticky='e', padx=(4 if c else 0, 2))
            ttk.Entry(ref, textvariable=var, width=wd).grid(row=0, column=2 * c + 1, sticky='w')
        # Load : always reads the data again (IMAS may have been updated) ; Reset : back to the loaded values
        for c, (txt, cmd) in enumerate((('Load', self.load_shot), ('Reset', self.reset))):   # tk buttons : narrower than ttk
            tk.Button(ref, text=txt, padx=3, pady=0, command=cmd).grid(row=0, column=6 + c, padx=(4 if c == 0 else 1, 0))
        self.shot_info = ttk.Label(ref, text='no shot loaded', foreground='gray', wraplength=400)
        self.shot_info.grid(row=1, column=0, columnspan=8, sticky='we', pady=(4, 0))
        # the info text wraps at the full width of the frame (= width of the input tabs)
        ref.bind('<Configure>', lambda e: self.shot_info.configure(wraplength=max(200, e.width - 16)))
        key = ttk.Frame(ref)
        key.grid(row=2, column=0, columnspan=8, sticky='w', pady=(4, 0))
        for bg, txt in (('white', 'shot value'), (CHANGED, 'changed'), (PLAN, 'default')):
            tk.Label(key, text='    ', bg=bg, relief='solid', bd=1).pack(side='left', padx=(0, 3))
            ttk.Label(key, text=txt, foreground='gray').pack(side='left', padx=(0, 10))

        nb = ttk.Notebook(left)
        nb.pack(fill='both', expand=True)
        tabs, self.scrolls = {}, []
        for name in ('Experiment', 'Machine', 'Map'):
            sf = ScrollFrame(nb)
            nb.add(sf, text=name)
            tabs[name] = sf.inner
            self.scrolls.append(sf)
        self._experiment_tab(tabs['Experiment'])
        self._machine_tab(tabs['Machine'])
        self._map_tab(tabs['Map'])

        btn = ttk.Frame(left, padding=(0, 6, 0, 0))
        btn.pack(fill='x')
        ttk.Button(btn, text='Run', command=lambda: self.run(True)).pack(side='left')   # map + profiles
        ttk.Button(btn, text='Profiles only', command=lambda: self.run(False)).pack(side='left', padx=4)
        ttk.Button(btn, text='Save figure...', command=self.save).pack(side='left')
        ttk.Button(btn, text='Save as default', command=self.save_defaults).pack(side='left', padx=4)
        stat = ttk.Frame(left, padding=(0, 4, 0, 0))
        stat.pack(fill='x')
        self.prog = ttk.Progressbar(stat, mode='indeterminate', length=60)
        self.prog.pack(side='left')
        self.status = ttk.Label(stat, text='', wraplength=420)
        self.status.pack(side='left', padx=6)

    def _fit_window(self):
        """Left panel as narrow and as tall as its content (no scroll bar if the screen allows)."""
        self.root.update_idletasks()
        wmax = max(sf.inner.winfo_reqwidth() for sf in self.scrolls)
        hmax = max(sf.inner.winfo_reqheight() for sf in self.scrolls)
        for sf in self.scrolls:
            sf.canvas.configure(width=wmax, height=hmax)
        self.root.update_idletasks()
        # Reference shot box as wide as the groups inside the tabs : same inset as a notebook page + group padx
        self.root.update()
        sf, nb = self.scrolls[0], self.scrolls[0].master
        grp = [c for c in sf.inner.winfo_children() if c.winfo_manager() == 'pack'][0]
        dl = grp.winfo_rootx() - nb.winfo_rootx()      # the page is symmetric once laid out (no scroll bar)
        if 0 <= dl < 80:
            self.ref_frame.pack_configure(padx=dl)
        self.root.update_idletasks()
        need = self.left.winfo_reqheight() + 16
        h = min(need, self.root.winfo_screenheight() - 90)
        self.root.geometry(f'1800x{h}+40+30')

    def _grow_height(self):
        """Taller window when the left panel needs more room (e.g. the shot info wraps to more lines)."""
        self.root.update_idletasks()
        need = min(self.left.winfo_reqheight() + 16, self.root.winfo_screenheight() - 90)
        if self.root.winfo_height() > 100 and need > self.root.winfo_height():   # (not while being built)
            self.root.geometry(f'{self.root.winfo_width()}x{need}')

    def _lframe(self, parent, title, help_key=None, bold=False, **kw):
        """LabelFrame whose title carries a '?' button for the help page (bold : section title)."""
        if help_key is None:
            return ttk.LabelFrame(parent, text=title, **kw)
        hdr = ttk.Frame(parent)
        ttk.Label(hdr, text=title, font=self.bold if bold else None).pack(side='left')
        tk.Button(hdr, text='?', width=1, padx=2, pady=0, font=self.bold,
                  command=lambda: self.show_help(help_key)).pack(side='left', padx=(6, 0))
        return ttk.LabelFrame(parent, labelwidget=hdr, **kw)

    def show_help(self, key):
        title, text = HELP[key]
        win = self.help_windows.get(key)
        if win is not None and win.winfo_exists():
            win.lift()
            return
        win = tk.Toplevel(self.root)
        win.title(f'Help: {title}')
        win.geometry('760x620')
        txt = tk.Text(win, wrap='word', font='TkFixedFont', padx=10, pady=8)
        sb = ttk.Scrollbar(win, command=txt.yview)
        txt.configure(yscrollcommand=sb.set)
        sb.pack(side='right', fill='y')
        txt.pack(fill='both', expand=True)
        txt.insert('1.0', text)
        txt.configure(state='disabled')
        self.help_windows[key] = win

    def _field(self, parent, row, key, label, unit, col=0, width=8, labelled=True):
        """One Params field : label | entry | unit."""
        if labelled:
            ttk.Label(parent, text=label).grid(row=row, column=col, sticky='w', padx=(2, 6))
        var = tk.StringVar()
        ent = tk.Entry(parent, textvariable=var, width=width, justify='right', relief='solid', bd=1)
        ent.grid(row=row, column=col + 1, sticky='w', pady=1)
        ttk.Label(parent, text=unit, foreground='gray').grid(row=row, column=col + 2, sticky='w', padx=(3, 6))
        var.trace_add('write', lambda *_: self._mark(key))
        ent.bind('<Return>', lambda e: self.preview())
        ent.bind('<FocusOut>', lambda e: self.preview())
        self.vars[key], self.entries[key] = var, ent

    def _group(self, parent, title, fields, pady=3, cols=1, help_key=None, bold=False):
        """LabelFrame with the fields, cols fields per row."""
        g = self._lframe(parent, title, help_key, bold=bold, padding=6)
        g.pack(fill='x', padx=4, pady=pady)
        for i, (k, lab, unit) in enumerate(fields):
            self._field(g, i // cols, k, lab, unit, col=3 * (i % cols), width=6 if cols > 1 else 8)
        g.nrows = (len(fields) + cols - 1) // cols
        return g

    def _experiment_tab(self, t):
        """What the experiment sets : operating point, plasma, heating powers and launch settings."""
        # Bt, Ip : the point of the profiles tab (+ on the map) ; the rest : the shot equilibrium
        self._group(t, 'Equilibrium', EQUILIBRIUM, cols=2, help_key='eq', bold=True, pady=2)
        q = self._lframe(t, 'q profile', 'q', bold=True, padding=6)
        q.pack(fill='x', padx=4, pady=2)
        self.q_meas = tk.IntVar(value=1)
        ttk.Radiobutton(q, text='measured q of the shot (NICE EQ_1), scaled as Bt/Ip', variable=self.q_meas, value=1,
                        command=self._q_changed).grid(row=0, column=0, columnspan=3, sticky='w')
        ttk.Radiobutton(q, text='analytic: j ~ (1-rho^2)^nu, axis q0', variable=self.q_meas, value=0,
                        command=self._q_changed).grid(row=1, column=0, sticky='w')
        self._field(q, 1, 'q0', '', '', col=1, width=6, labelled=False)
        nt = self._lframe(t, 'ne & Te profiles', 'nete', bold=True, padding=6)
        nt.pack(fill='x', padx=4, pady=2)
        for c, fields in enumerate(NE_TE):                 # ne left, Te right
            for r, (k, lab, unit) in enumerate(fields):
                self._field(nt, r, k, lab, unit, col=3 * c, width=6)
        self.ne0_label = ttk.Label(nt, text='', foreground='gray')
        self.ne0_label.grid(row=len(NE_TE[0]), column=0, columnspan=6, sticky='w', padx=(2, 0))

        lh = self._lframe(t, 'LH', 'lh', bold=True, padding=6)
        lh.pack(fill='x', padx=4, pady=2)
        ttk.Label(lh, text='').grid(row=0, column=0)
        ttk.Label(lh, text='LH1 / FAM', font=self.bold).grid(row=0, column=1, columnspan=2)
        ttk.Label(lh, text='LH2 / PAM', font=self.bold).grid(row=0, column=3, columnspan=2)
        for r, (k, lab, unit) in enumerate(LH_LAUNCH, start=1):
            ttk.Label(lh, text=lab).grid(row=r, column=0, sticky='w', padx=(2, 6))
            for c, n in enumerate((1, 2)):
                self._field(lh, r, f'{k}{n}', lab, unit, col=2 * c, width=7, labelled=False)
        ttk.Label(lh, text='limits: FAM 4 MW, n|| 2.0+-0.3 ; PAM 3 MW, n|| 1.7+-0.3 ; P = 0: off',
                  foreground='gray').grid(row=3, column=0, columnspan=5, sticky='w')

        g = self._group(t, 'EC', EC_EXP, cols=2, help_key='ech', bold=True, pady=2)
        ttk.Label(g, text='+-25 deg; only (0, 0) so far', foreground='gray').grid(
            row=1, column=3, columnspan=3, sticky='w', padx=(2, 0))
        g = self._group(t, 'IC', IC_EXP, cols=2, help_key='ic', bold=True, pady=2)
        ttk.Label(g, text='P = 0: off', foreground='gray').grid(row=0, column=6, sticky='w', padx=(6, 0))

        pv = ttk.LabelFrame(t, text='Preview at the operating point (Enter or leave a field to update)', padding=2)
        pv.pack(fill='x', padx=4, pady=2)
        self.pfig = Figure(figsize=(4.6, 2.2), dpi=90)
        self.pcanvas = FigureCanvasTkAgg(self.pfig, master=pv)
        self.pcanvas.get_tk_widget().pack(fill='x')

    def _machine_tab(self, t):
        """Fixed by the hardware (frequencies, launcher geometry) or by the models."""
        lh = self._lframe(t, 'LH', 'lh', bold=True, padding=6)
        lh.pack(fill='x', padx=4, pady=3)
        lc = ttk.Frame(lh)
        lc.pack(fill='x')
        for i, (k, lab, unit) in enumerate(LH_COMMON):
            self._field(lc, 0, k, lab, unit, col=3 * i, width=7)
        self._group(lh, 'LH model (heuristic; calibrated with WEST 2026 data)', LH_MODEL, pady=(6, 0), cols=2)

        ec = self._lframe(t, 'EC', 'ech', bold=True, padding=6)
        ec.pack(fill='x', padx=4, pady=3)
        for title, fields in EC_GROUPS:
            g = self._group(ec, title, fields, pady=(2, 2), cols=2)
            if title.startswith('Absorption'):
                self.refract = tk.IntVar(value=1)
                ttk.Checkbutton(g, text='refraction (cold O-mode ray); off: straight beam', variable=self.refract,
                                command=self._mark_all).grid(row=g.nrows, column=0, columnspan=6, sticky='w')

        self._group(t, 'IC', IC_MACHINE, cols=2, help_key='ic', bold=True)

    def _map_tab(self, t):
        for title, hk, fields in MAP_GROUPS:
            g = self._lframe(t, title, hk, bold=True, padding=6)
            g.pack(fill='x', padx=4, pady=3)
            r = 0
            for k, lab, unit, kind in fields:
                var = tk.StringVar()
                if kind == 'list':       # label on its own row, the entry below over the full width
                    ttk.Label(g, text=f'{lab} [{unit}]').grid(row=r, column=0, columnspan=3, sticky='w', padx=(2, 6))
                    ent = tk.Entry(g, textvariable=var, width=36, relief='solid', bd=1)
                    ent.grid(row=r + 1, column=0, columnspan=3, sticky='w', padx=(2, 0), pady=1)
                    r += 2
                else:
                    ttk.Label(g, text=lab).grid(row=r, column=0, sticky='w', padx=(2, 6))
                    ent = tk.Entry(g, textvariable=var, width=8, justify='right', relief='solid', bd=1)
                    ent.grid(row=r, column=1, sticky='w', pady=1)
                    ttk.Label(g, text=unit, foreground='gray').grid(row=r, column=2, sticky='w', padx=3)
                    r += 1
                self.map_vars[k], self.map_entries[k] = var, ent
                var.trace_add('write', lambda *_, e=ent: e.configure(bg='white'))
            if title.startswith('EC target'):
                self.use_frac = tk.IntVar(value=0)
                ttk.Checkbutton(g, text='instead: EC at a fraction of the q=2 radius', variable=self.use_frac).grid(
                    row=r, column=0, columnspan=2, sticky='w')
                var = tk.StringVar(value='0.5')
                ent = tk.Entry(g, textvariable=var, width=9, justify='right', relief='solid', bd=1)
                ent.grid(row=r + 1, column=1, sticky='w')
                ttk.Label(g, text='fraction (0 axis, 1 q=2)').grid(row=r + 1, column=0, sticky='w', padx=(2, 6))
                self.map_vars['frac'], self.map_entries['frac'] = var, ent
                var.trace_add('write', lambda *_, e=ent: e.configure(bg='white'))
        ttk.Label(t, text='colour of the map: menu above the Bt-Ip map', foreground='gray').pack(anchor='w', padx=8)

    def _build_right(self):
        right = ttk.Frame(self.root, padding=4)
        right.pack(side='left', fill='both', expand=True)
        self.nb = ttk.Notebook(right)
        self.nb.pack(fill='both', expand=True)
        self.views = {}
        for name in ('Shot', 'Bt-Ip map', 'Profiles', 'ECE distribution'):
            tab = ttk.Frame(self.nb)
            self.nb.add(tab, text=name)
            if name == 'Shot':
                bar = ttk.Frame(tab, padding=(4, 4))
                bar.pack(side='top', fill='x')
                ttk.Label(bar, text='Shots:').pack(side='left')
                self.cmp_var = tk.StringVar()
                ent = ttk.Entry(bar, textvariable=self.cmp_var, width=34)
                ent.pack(side='left', padx=4)
                ent.bind('<Return>', lambda e: self.compare_shots())
                ttk.Button(bar, text='Compare', command=self.compare_shots).pack(side='left')
                ttk.Button(bar, text='Load at this time', command=self.load_shot).pack(side='left', padx=8)
                self.ov_label = ttk.Label(bar, text='Load a shot, add shots to compare; click a trace (or <- / ->) for the time')
                self.ov_label.pack(side='left', padx=4)
                self._build_table(tab)
            if name == 'Bt-Ip map':
                bar = ttk.Frame(tab, padding=(4, 4))
                bar.pack(side='top', fill='x')
                ttk.Label(bar, text='Colour:').pack(side='left')
                self.color_items = [f'{k}  :  {v[1]}' for k, v in m.COLOR_MAPS.items()]
                self.color = tk.StringVar(value=self.color_items[0])
                cb = ttk.Combobox(bar, textvariable=self.color, values=self.color_items, state='readonly', width=58)
                cb.pack(side='left', padx=4)
                cb.bind('<<ComboboxSelected>>', lambda e: self.recolor())
                tk.Button(bar, text='?', width=1, padx=2, pady=0, font=self.bold,
                          command=lambda: self.show_help('color')).pack(side='left', padx=4)
            f = ttk.Frame(tab)
            f.pack(fill='both', expand=True)
            self.views[name] = dict(frame=f, fig=None, canvas=None, bar=None)
            ttk.Label(f, text='press Run', foreground='gray').pack(expand=True)
        lf = ttk.Frame(self.nb)
        self.nb.add(lf, text='Log')
        self.log = tk.Text(lf, font='TkFixedFont', wrap='none')
        ys, xs = ttk.Scrollbar(lf, command=self.log.yview), ttk.Scrollbar(lf, orient='horizontal', command=self.log.xview)
        self.log.configure(yscrollcommand=ys.set, xscrollcommand=xs.set)
        ys.pack(side='right', fill='y')
        xs.pack(side='bottom', fill='x')
        self.log.pack(fill='both', expand=True)

    # ------------------------------------------------------------- values
    def _fmt(self, v):
        return str(v) if isinstance(v, int) else f'{v:.6g}'

    def _fill(self, p):
        for k, var in self.vars.items():
            var.set(self._fmt(getattr(p, k)))
        self.refract.set(int(p.ec_refract))
        self.q_meas.set(int(p.q_meas) if p.prof is not None else 0)
        self._q0_state()
        self._mark_all()
        self.preview()

    def _q0_state(self):
        """The axis q0 is used only by the analytic q : its entry is disabled with the measured q."""
        self.entries['q0'].configure(state='disabled' if self.q_meas.get() else 'normal')

    def _fill_map_defaults(self):
        ap, _ = m.build_parser()
        a = ap.parse_args(['--shot', '0', '--time', '0'])
        vals = dict(bt_lo=a.bt_range[0], bt_hi=a.bt_range[1], ip_lo=a.ip_range[0], ip_hi=a.ip_range[1],
                    offset=a.offset, bt_points=' '.join(f'{b:g}' for b in a.bt_points), cover=a.cover,
                    inside=a.inside, dr_axis=a.dr_axis, dz_axis=a.dz_axis, q2_err=a.q2_err,
                    u_lo=a.u_range[0], u_hi=a.u_range[1])
        for k, v in vals.items():
            self.map_vars[k].set(v if isinstance(v, str) else f'{v:g}')
        for k, v in self.saved_map.items():           # 'Save as default'
            if k in self.map_vars:
                self.map_vars[k].set(v)
        try:
            if 'use_frac' in self.saved_map:
                self.use_frac.set(int(float(self.saved_map['use_frac'])))
        except ValueError:
            pass

    def _read(self, key, kind):
        ent = self.entries[key] if key in self.entries else self.map_entries[key]
        txt = (self.vars[key] if key in self.vars else self.map_vars[key]).get().strip()
        try:
            x = [float(x) for x in txt.replace(',', ' ').split()] if kind == 'list' else [float(txt)]
            if not x or not np.all(np.isfinite(x)):
                raise ValueError
            if kind is int and not x[0].is_integer():          # e.g. a harmonic of 1.5
                raise ValueError
            v = x if kind == 'list' else kind(x[0])
        except (ValueError, OverflowError):
            ent.configure(bg=BAD)
            raise ValueError(f'cannot read "{txt}"' + (' (whole number)' if kind is int else ''))
        return v

    def params(self):
        """Params from the fields (and the shot profiles); raises ValueError for a bad field."""
        bad, vals = [], {}
        for k in self.vars:
            try:
                vals[k] = self._read(k, type(getattr(self.defaults, k)))
            except ValueError:
                bad.append(k)
        for k in POSITIVE:
            if k in vals and vals[k] <= 0:
                self.entries[k].configure(bg=BAD)
                bad.append(f'{k} (must be > 0)')
        if bad:
            raise ValueError('bad value: ' + ', '.join(bad))
        vals['ec_refract'] = int(self.refract.get())
        vals['q_meas'] = int(self.q_meas.get())
        base = self.shot_base if self.shot_base is not None else self.defaults
        return replace(base, **vals)

    def map_options(self):
        ap, _ = m.build_parser()
        a = ap.parse_args(['--shot', str(self.shot_base.prof['shot']), '--time', f"{self.shot_base.prof['time']:g}"])
        r = {}
        for _, _, fields in MAP_GROUPS:
            for k, _, _, kind in fields:
                r[k] = self._read(k, kind)
        a.bt_range, a.ip_range, a.u_range = [r['bt_lo'], r['bt_hi']], [r['ip_lo'], r['ip_hi']], [r['u_lo'], r['u_hi']]
        a.offset, a.bt_points, a.cover, a.inside = r['offset'], r['bt_points'], r['cover'], r['inside']
        a.dr_axis, a.dz_axis, a.q2_err = r['dr_axis'], r['dz_axis'], r['q2_err']
        a.frac = self._read('frac', float) if self.use_frac.get() else None
        a.color = self.color_key()
        return a

    def color_key(self):
        return self.color.get().split()[0]

    def recolor(self):
        """Redraw the map with another colour quantity (no new computation)."""
        if self.last is None or self.busy:
            return
        res, a, p = self.last
        a.color = self.color_key()
        fm, fe = Figure(figsize=(9, 7.5)), Figure(figsize=(9, 6))
        FigureCanvasAgg(fm)
        FigureCanvasAgg(fe)
        m.draw(res, a, p, fm, fe, mark=(p.bt, p.ip), short=True)
        enlarge(fm)
        enlarge(fe)
        self._show('Bt-Ip map', fm)
        self._show('ECE distribution', fe)
        self.set_status(f'colour: {a.color}')

    def _ref_value(self, key):
        """(reference value, from the shot) of a field : the value measured in the shot, or, for a
        field that the shot does not give, the default value."""
        base = self.shot_base if self.shot_base is not None else self.defaults
        sv = (base.prof or {}).get('shot_values', {}) if base.prof is not None else {}
        if key in sv:
            return sv[key], True
        return getattr(base, key), False

    def _mark(self, key):
        """white : shot value ; yellow : differs from the shot value (or, for a field the shot does not
        give, from its default) ; grey : default value (not given by the shot)."""
        ent, txt = self.entries[key], self.vars[key].get().strip()
        ref, from_shot = self._ref_value(key)
        try:
            same = abs(float(txt) - float(ref)) <= 2e-5 * max(1.0, abs(float(ref)))
        except ValueError:
            ent.configure(bg=BAD)
            return
        ent.configure(bg=CHANGED if not same else ('white' if from_shot else PLAN))

    def _mark_all(self):
        for k in self.vars:
            self._mark(k)

    def changed(self):
        ref = self.shot_base if self.shot_base is not None else self.defaults
        try:
            p = self.params()
        except ValueError:
            return []
        out = []
        for k in list(self.vars) + ['ec_refract', 'q_meas']:
            if k == 'q0' and p.q_meas:            # not used with the measured q
                continue
            r = self._ref_value(k)[0] if k in self.vars else getattr(ref, k)
            if abs(float(getattr(p, k)) - float(r)) > 2e-5 * max(1.0, abs(float(r))):
                out.append(k)
        return out

    def _q_changed(self):
        if self.q_meas.get() and self.shot_base is None:
            self.q_meas.set(0)
            self.set_status('measured q needs a reference shot')
        self._q0_state()
        self.preview()

    # ------------------------------------------------------------- preview of the profiles
    def preview(self):
        try:
            p = self.params()
        except ValueError:
            return
        rho = np.linspace(0, 1, 201)
        ne, te = w.ne_profile(p, rho) / 1e19, w.te_profile(p, rho)
        q = w.q_profile(p, rho)[0]
        rq = w.q_surface(p, 2.0)
        self.ne0_label.configure(text=f'ne0 = {ne[0]:.2f}e19 m-3,  ne0 / O-mode cut-off = {w.ec_cutoff_frac(p):.2f}')
        f = self.pfig
        f.clear()
        a1, a2 = f.add_subplot(211), f.add_subplot(212)
        a1.plot(rho, ne, 'k-', label='ne [1e19]')
        a1.plot(rho, te, 'r-', label='Te [keV]')
        a1.legend(fontsize=7, loc='upper right')
        a1.set_xticklabels([])
        a1.tick_params(labelsize=7)
        a2.plot(rho, q, color='tab:purple')
        a2.axhline(2, color='gray', ls=':', lw=0.8)
        if np.isfinite(rq):
            a2.plot(rq, 2, 'o', color='tab:purple', ms=4)
            a2.text(rq, 2.3, f'q=2 at rho {rq:.2f}', fontsize=7, color='tab:purple')
        a2.set_ylim(0, min(8, np.nanmax(q) * 1.05))
        a2.set_xlabel('rho', fontsize=8)
        a2.set_ylabel('q', fontsize=8)
        a2.tick_params(labelsize=7)
        f.tight_layout(pad=0.3, h_pad=0.2)
        self.pcanvas.draw_idle()

    # ------------------------------------------------------------- actions
    def set_status(self, txt):
        self.status.configure(text=txt)
        self._grow_height()            # a long message (or shot info) may need another line

    def _start(self, txt, target):
        if self.busy:
            self.set_status('busy, wait for the current job')
            return
        self.busy = True
        import gc
        gc.collect()          # free Tk objects here, not in the worker thread ('main thread is not in main loop')
        self.prog.start(12)
        self.set_status(txt)
        threading.Thread(target=target, daemon=True).start()

    def _done(self):
        self.busy = False
        self.prog.stop()

    def load_shot(self):
        try:
            shot, time, dt = int(self.shot_var.get()), float(self.time_var.get()), float(self.dt_var.get())
        except ValueError:
            self.set_status('shot, time and dt must be numbers')
            return
        try:
            shots = self._shot_list(shot)
        except ValueError:
            shots = [shot]

        defaults = self.defaults

        def job():
            buf = io.StringIO()
            try:
                with contextlib.redirect_stdout(buf):
                    p = w.load_shot(shot, time, dt, base=defaults)   # defaults for what the shot does not give
                notes = [l.strip().replace('[load_shot] ', '') for l in buf.getvalue().splitlines() if l.strip()]
                ok, errors = self._read_shots(shots, fresh=(shot,))   # the reference shot : read again
                self.jobs.put(('loaded', p, ok, time, errors, notes))
            except Exception as e:          # file missing, no data at that time, ...
                self.jobs.put(('error', f'load failed: {e}'))
        self._start(f'loading #{shot} at {time:g} s ...', job)

    def reset(self):
        """Fields back to the values given by the last Load (no new reading) ; the defaults without a shot."""
        self._fill(self.shot_base if self.shot_base is not None else self.defaults)
        self.set_status('fields reset to the loaded shot values and the defaults' if self.shot_base is not None
                        else 'fields reset to the defaults')

    def save_defaults(self):
        """Store the values of all fields (both input tabs and the Map tab) as the defaults."""
        if self.busy:
            self.set_status('busy, wait for the current job')
            return
        try:
            p = self.params()
            for _, _, fields in MAP_GROUPS:
                for k, _, _, kind in fields:
                    self._read(k, kind)
            self._read('frac', float)
        except ValueError as e:
            self.set_status(f'defaults not saved: {e}')
            return
        if not messagebox.askyesno(
                'Save as default',
                'Save the values now in all fields as the defaults?\n\n'
                'They are used at start-up and for the fields that a shot does not give '
                '(shot values still replace the others when a shot is loaded).\n\n'
                f'File: {DEFAULTS_FILE}\n(delete it to go back to the built-in values)', parent=self.root):
            return
        vals = {k: getattr(p, k) for k in list(self.vars) + list(SAVED_KEYS)}
        mp = {k: v.get().strip() for k, v in self.map_vars.items()}
        mp['use_frac'] = str(int(self.use_frac.get()))
        data = dict(saved=datetime.datetime.now().isoformat(timespec='seconds'), params=vals, map=mp)
        tmp = DEFAULTS_FILE + '.tmp'
        try:
            with open(tmp, 'w') as fh:
                json.dump(data, fh, indent=1)
            os.replace(tmp, DEFAULTS_FILE)
        except OSError as e:
            self.set_status(f'defaults not saved: {e}')
            return
        self.defaults = replace(self.defaults, **vals)
        self.saved_map = mp
        if self.shot_base is not None:            # the fields the shot does not give take the new defaults
            sv = self.shot_base.prof.get('shot_values', {})
            self.shot_base = replace(self.shot_base, **{k: v for k, v in vals.items() if k not in sv})
        self._mark_all()
        self.set_status(f'defaults saved ({os.path.basename(DEFAULTS_FILE)})')

    def run(self, with_map):
        if self.shot_base is None:
            self.set_status('load a reference shot first')
            return
        pr = self.shot_base.prof
        try:
            same = int(self.shot_var.get()) == pr['shot'] and abs(float(self.time_var.get()) - pr['time']) < 1e-6
        except ValueError:
            same = False
        if not same:
            self.set_status(f"Shot/Time fields differ from the loaded #{pr['shot']} at {pr['time']:g} s: "
                            'press Load first (or set them back)')
            return
        try:
            p = self.params()
            a = self.map_options() if with_map else None
        except ValueError as e:
            self.set_status(str(e))
            return
        changed = self.changed()

        def job():
            buf = io.StringIO()
            try:
                with contextlib.redirect_stdout(buf):
                    print(f'===== profiles at Bt {p.bt:g} T, Ip {p.ip:g} MA' + (f'  [changed: {", ".join(changed)}]' if changed else ''))
                    w.summary(p)
                    fp = Figure(figsize=(15, 9))
                    FigureCanvasAgg(fp)
                    w.make_figure(p, fig=fp, short=True)
                    fp._fixed_margins = True
                    fp._profiles = True
                    enlarge(fp, legends=False)
                    fm = fe = res = None
                    if a is not None:
                        print('\n===== Bt-Ip map')
                        m._EC_CACHE.clear()
                        res = m.compute(a, p, changed=changed)
                        fm, fe = Figure(figsize=(9, 7.5)), Figure(figsize=(9, 6))
                        FigureCanvasAgg(fm)
                        FigureCanvasAgg(fe)
                        m.draw(res, a, p, fm, fe, mark=(p.bt, p.ip), short=True)
                        enlarge(fm)
                        enlarge(fe)
                self.jobs.put(('figures', (fp, fm, fe, (res, a, p) if res is not None else None, buf.getvalue())))
            except Exception as e:
                import traceback
                self.jobs.put(('error', f'{type(e).__name__}: {e}', buf.getvalue() + traceback.format_exc()))
        self._start('computing the map (a few s) ...' if with_map else 'computing the profiles ...', job)

    def save(self):
        name = self.nb.tab(self.nb.select(), 'text')
        v = self.views.get(name)
        if not v or v['fig'] is None:
            self.set_status('nothing to save in this tab')
            return
        shot = self.shot_base.prof['shot'] if self.shot_base is not None else 0
        default = {'Shot': f'west_shot_{shot}_gui.png',
                   'Bt-Ip map': f'west_bt_ip_map_{shot}_gui.png', 'Profiles': f'west_hcd_location_{shot}_gui.png',
                   'ECE distribution': f'west_ece_distribution_{shot}_gui.png'}[name]
        fn = filedialog.asksaveasfilename(initialdir=FIGDIR, initialfile=default, defaultextension='.png')
        if fn:
            try:
                v['fig'].savefig(fn, dpi=130, bbox_inches='tight')
                self.set_status(f'saved {fn}')
            except Exception as e:
                self.set_status(f'not saved: {e}')

    # ------------------------------------------------------------- Shot tab : comparison
    TABLE = (('shot', 'shot', 62, '{:d}'), ('Bt', 'Bt [T]', 58, '{:.2f}'), ('Ip', 'Ip [MA]', 62, '{:.3f}'),
             ('BtIp', 'Bt/Ip', 56, '{:.2f}'), ('ne', 'ne [1e19]', 70, '{:.2f}'), ('P_LH1', 'LH1 [MW]', 68, '{:.2f}'),
             ('P_LH2', 'LH2 [MW]', 68, '{:.2f}'), ('q0', 'q0', 50, '{:.2f}'), ('R_q2', 'R q=2 HFS', 78, '{:.3f}'),
             ('shear', 'shear q=2', 72, '{:.2f}'), ('Te0', 'Te0 ECE [keV]', 92, '{:.2f}'), ('W_MHD', 'W_MHD [kJ]', 84, '{:.0f}'))

    def _build_table(self, tab):
        """Comparison table under the Shot figure : values at the selected time; click a column title
        to sort, click a row to make that shot the reference."""
        f = ttk.Frame(tab, padding=(4, 2))
        f.pack(side='bottom', fill='x')
        ttk.Label(f, text='values at the selected time  (click a title to sort, a row to make that shot the reference)',
                  foreground='gray').pack(anchor='w')
        cols = [c[0] for c in self.TABLE]
        self.table = ttk.Treeview(f, columns=cols, show='headings', height=3, selectmode='browse')
        for key, title, width, _ in self.TABLE:
            self.table.heading(key, text=title, command=lambda k=key: self._sort(k))
            self.table.column(key, width=width, anchor='center', stretch=True)
        self.table.pack(fill='x')
        self.table.tag_configure('ref', font=self.bold)
        self.table.bind('<<TreeviewSelect>>', self._table_pick)

    def _sort(self, key):
        self.sort_rev = (not self.sort_rev) if self.sort_col == key else False
        self.sort_col = key
        self._fill_table()

    def _fill_table(self):
        if self.ov is None:
            return
        rows = self.ov.values()
        if self.sort_col:
            rows.sort(key=lambda r: (np.isnan(r[self.sort_col]) if isinstance(r[self.sort_col], float) else False,
                                     r[self.sort_col]), reverse=self.sort_rev)
        self.table.delete(*self.table.get_children())
        ref = self.shot_base.prof['shot'] if self.shot_base is not None else None
        for r in rows:
            cells = ['-' if isinstance(r[k], float) and not np.isfinite(r[k]) else fmt.format(r[k]) for k, _, _, fmt in self.TABLE]
            tag = f"c{r['shot']}"
            self.table.tag_configure(tag, foreground=matplotlib.colors.to_hex(self.ov.colors[r['shot']]))
            self.table.insert('', 'end', iid=str(r['shot']), values=cells, tags=(tag, 'ref') if r['shot'] == ref else (tag,))
        self.table.configure(height=min(max(len(rows), 1), 8))
        for key, title, _, _ in self.TABLE:
            mark = (' v' if self.sort_rev else ' ^') if key == self.sort_col else ''
            self.table.heading(key, text=title + mark)

    def _table_pick(self, event=None):
        sel = self.table.selection()
        if not sel or self.ov is None:
            return
        shot = int(sel[0])
        self.shot_var.set(str(shot))
        self.time_var.set(f'{self.ov.t:.3f}')
        self.ov.set_ref(shot)
        self.views['Shot']['canvas'].draw_idle()
        self.set_status(f'reference #{shot} at {self.ov.t:.3f} s selected: press "Load at this time"')

    def _shot_list(self, extra=None):
        """Shots of the Shots entry (the reference shot first if it is not in the list)."""
        try:
            shots = [int(x) for x in self.cmp_var.get().replace(',', ' ').split()]
        except ValueError:
            raise ValueError('Shots: whole numbers separated by spaces')
        if extra is not None and extra not in shots:
            shots.insert(0, extra)
        out = []
        for x in shots:
            if x not in out:
                out.append(x)
        return out

    def _read_shots(self, shots, fresh=()):
        """Read the overview data of the shots not yet in the cache, and always of those in fresh
        (worker thread); returns (data, errors)."""
        errors = []
        for s_ in shots:
            if s_ not in self.ov_cache or s_ in fresh:
                try:
                    self.ov_cache[s_] = so.read_shot(s_)
                except Exception as e:
                    errors.append(f'#{s_}: {e}')
        return [s_ for s_ in shots if s_ in self.ov_cache], errors

    def compare_shots(self):
        try:
            shots = self._shot_list(self.shot_base.prof['shot'] if self.shot_base is not None else None)
        except ValueError as e:
            self.set_status(str(e))
            return
        if not shots:
            self.set_status('Shots: enter shot numbers')
            return
        try:
            t = self.ov.t if self.ov is not None else float(self.time_var.get() or 8)
        except ValueError:
            self.set_status('Time must be a number')
            return

        def job():
            ok, errors = self._read_shots(shots)
            self.jobs.put(('compare', ok, errors, t))
        self._start(f'reading {len(shots)} shot(s) ...', job)

    def _overview(self, shots, t):
        """(Re)draw the Shot tab for the shots; the same shots (with the same data) only move the time marker."""
        if not shots:
            return
        self.cmp_var.set(' '.join(str(x) for x in shots))
        ref = self.shot_base.prof['shot'] if self.shot_base is not None else shots[0]
        same_data = self.ov is not None and all(a is b for a, b in zip(self.ov.ds, [self.ov_cache[x] for x in shots]))
        if self.ov is not None and shots == self.ov_shots and same_data:
            self.ov.set_ref(ref)
            self._ov_time(t)
            return
        self.ov_shots = list(shots)
        fig = Figure(figsize=(12, 9.5))
        fig._fixed_margins = True
        self.ov = so.Overview(fig, [self.ov_cache[x] for x in shots], t, ref=ref)
        self._show('Shot', fig)
        c = self.views['Shot']['canvas']
        c.mpl_connect('button_press_event', self._ov_click)
        c.mpl_connect('key_press_event', self._ov_key)
        self._ov_time(t)
        if self.last is None:
            self.nb.select(0)

    def _ov_time(self, t):
        self.ov.set_time(t)
        self.views['Shot']['canvas'].draw_idle()
        pr = self.shot_base.prof if self.shot_base is not None else None
        self.ov_label.configure(text=f"t = {self.ov.t:.3f} s" + (f"   (reference #{pr['shot']} loaded at {pr['time']:g} s)" if pr else ''))
        self._fill_table()

    def _ov_click(self, event):
        bar = self.views['Shot']['bar']
        if event.inaxes is None or (bar is not None and bar.mode) or event.inaxes in (self.ov.pax, self.ov.tax2, self.ov.eax):
            return
        self.views['Shot']['canvas'].get_tk_widget().focus_set()
        self._ov_time(event.xdata)
        self.time_var.set(f'{self.ov.t:.3f}')

    def _ov_key(self, event):
        step = {'left': -0.1, 'right': 0.1, 'shift+left': -0.01, 'shift+right': 0.01}.get(event.key)
        if step and self.ov is not None:
            self._ov_time(self.ov.t + step)
            self.time_var.set(f'{self.ov.t:.3f}')

    def _show(self, name, fig):
        v = self.views[name]
        for child in v['frame'].winfo_children():
            child.destroy()
        canvas = FigureCanvasTkAgg(fig, master=v['frame'])
        bar = NavigationToolbar2Tk(canvas, v['frame'], pack_toolbar=False)
        bar.update()
        bar.pack(side='bottom', fill='x')
        canvas.get_tk_widget().pack(fill='both', expand=True)
        # the canvas resizes the figure to the window : lay the panels out again for the new size
        def on_resize(event, fig=fig, canvas=canvas):
            if event.width > 200 and event.height > 200:
                relayout(fig)
                canvas.draw_idle()
        canvas.mpl_connect('resize_event', on_resize)
        canvas.draw()
        v.update(fig=fig, canvas=canvas, bar=bar)

    def _poll(self):
        """Results of the worker jobs (main thread). An error in one result is reported and the
        polling goes on (it is rescheduled in any case)."""
        try:
            while True:
                try:
                    item = self.jobs.get_nowait()
                except queue.Empty:
                    break
                self._done()
                try:
                    self._handle(*item)
                except Exception as e:
                    import traceback
                    self.set_status(f'{type(e).__name__}: {e}  (details in the Log tab)')
                    self.log.insert('end', traceback.format_exc() + '\n')
                    self.log.see('end')
        finally:
            self.root.after(100, self._poll)

    def _handle(self, kind, *data):
        if kind == 'loaded':
            p, shots, t_load, errors, notes = data
            # fields the shot does not give (EC, IC, n||, models, ...) keep what is in them now
            sv = p.prof.get('shot_values', {})
            keep = {k: v.get() for k, v in self.vars.items() if k not in sv}
            refract = self.refract.get()
            self.shot_base = p
            self._overview(shots, t_load)
            pr = p.prof
            fit = 'te0' in sv
            self.shot_info.configure(
                text=f"#{pr['shot']} t={pr['time']:g}s: Bt {pr['bt']:.2f} T, Ip {pr['ip']:.3f} MA, nbar "
                     + (f"{p.nbar:.2f}e19" if 'nbar' in sv else 'n/a') + ", "
                     + (f"Te0 {p.te0:.2f} keV (fit)" if fit else 'Te0 not fitted') + ", "
                     f"LH {pr['plh_meas'][0]:.2f}/{pr['plh_meas'][1]:.2f} MW, "
                     f"N|| {pr['npar_meas'][0]:.2f}/{pr['npar_meas'][1]:.2f} (measured), "
                     f"R_axis {p.raxis:.3f} m, a {p.a:.3f} m",
                foreground='black')
            self._fill(p)
            for k, v in keep.items():
                self.vars[k].set(v)
            self.refract.set(refract)
            self._mark_all()
            self.preview()
            msg = f"loaded #{pr['shot']}; shot values set, other fields kept"
            if notes:
                msg += '  (' + '; '.join(notes) + ')'
            if errors:
                msg += f"  (not read: {'; '.join(errors)})"
            self.set_status(msg)
        elif kind == 'compare':
            shots, errors, t = data
            self._overview(shots, t)
            self.set_status(f"comparing {len(shots)} shot(s)" + (f"  (not read: {'; '.join(errors)})" if errors else ''))
        elif kind == 'figures':
            fp, fm, fe, last, text = data[0]
            self._show('Profiles', fp)
            stale = ''
            if fm is not None:
                self.last = last
                self._show('Bt-Ip map', fm)
                self._show('ECE distribution', fe)
                self.nb.select(1)
                if self.color_key() != last[1].color:       # colour picked while the map was computed
                    self.recolor()
            else:
                self.nb.select(2)
                if self.last is not None:
                    stale = '; Bt-Ip map and ECE tabs: from the last Run'
            self.log.insert('end', text + '\n')
            self.log.see('end')
            notes = [l.strip() for l in text.splitlines() if 'WARNING' in l or 'NOTE' in l]
            self.set_status('done' + (f'  ({len(notes)} notes/warnings in the Log tab)' if notes else '') + stale)
        elif kind == 'error':
            self.set_status(data[0])
            if len(data) > 1:
                self.log.insert('end', data[1] + '\n')
                self.log.see('end')


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument('--shot', type=int, default=None)
    ap.add_argument('--time', type=float, default=8.0)
    a = ap.parse_args()
    root = tk.Tk()
    App(root, a.shot, a.time)
    root.mainloop()


if __name__ == '__main__':
    main()
