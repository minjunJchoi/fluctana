"""
Tk widgets with the look of the OMFITx widgets, used by fluctana_gui.py

  Label = [value]  D  ?      D : set the default value, ? : help
"""

import ast
import re
import tkinter as tk
import tkinter.font
from tkinter import ttk

from matplotlib.figure import Figure
from matplotlib.backends.backend_tkagg import FigureCanvasTkAgg, NavigationToolbar2Tk

BG = '#d9d9d5'       # background of the OMFIT GUI
BG_TAB = '#b9b3a8'   # tab not selected
BG_ACTIVE = '#ececea'
BG_ERROR = '#ffb3b3' # value cannot be read
FG = 'black'


class GuiError(Exception):
    """Wrong input or no data : shown to the user without traceback"""


#### ====================== Style ======================
def set_style(root):
    families = tkinter.font.families(root)
    mono = next((f for f in ['DejaVu Sans Mono', 'Menlo', 'Courier New'] if f in families), 'Courier')
    font = tkinter.font.Font(root=root, name='FluctanaFont', family=mono, size=12)
    bold = tkinter.font.Font(root=root, name='FluctanaBold', family=mono, size=12, weight='bold')
    root.fluctana_fonts = (font, bold) # keep the references

    root.configure(bg=BG)
    root.option_add('*TCombobox*Listbox.font', font)
    root.option_add('*TCombobox*Listbox.background', 'white')
    root.option_add('*TCombobox*Listbox.foreground', FG)

    s = ttk.Style(root)
    s.theme_use('clam')
    s.configure('.', background=BG, foreground=FG, font=font, fieldbackground='white', insertcolor=FG)
    s.configure('TButton', font=bold, padding=(6, 4))
    s.configure('Small.TButton', font=font, padding=(2, 1), width=4)
    s.map('TButton', background=[('disabled', BG), ('active', BG_ACTIVE)], foreground=[('disabled', '#8f8f8f')])
    s.configure('TEntry', padding=2)
    s.configure('Error.TEntry', fieldbackground=BG_ERROR, padding=2)
    s.map('TCombobox', fieldbackground=[('readonly', BG)], foreground=[('readonly', FG)],
          selectbackground=[('readonly', BG)], selectforeground=[('readonly', FG)])
    s.configure('White.TCombobox', fieldbackground='white')
    s.map('TCheckbutton', background=[('active', BG_ACTIVE)])
    s.configure('TNotebook', background=BG)
    s.configure('TNotebook.Tab', background=BG_TAB, padding=(8, 3))
    s.map('TNotebook.Tab', background=[('selected', BG)])
    s.configure('Title.TLabel', font=bold)


#### ====================== Values <-> text ======================
def parse_list(text):
    # "['A1', 'A2']", "A1, A2" or "A1 A2" -> ['A1', 'A2']
    text = re.sub(r"(['\"])\s+(?=['\"])", r'\1, ', text.strip()) # 'A1' 'A2' (e.g. printed numpy array)
    try:
        value = ast.literal_eval(text)
        if isinstance(value, str): value = [value]
        value = [str(v) for v in value]
    except (ValueError, SyntaxError, TypeError):
        value = re.split(r'[\s,]+', re.sub(r'[\[\]()\'"]', ' ', text))
    return [v.strip() for v in value if v.strip()]

def parse_pair(text):
    # "[0, 50]" or "0 50" -> [0, 50]
    value = [parse_number(v) for v in re.split(r'[\s,]+', re.sub(r'[\[\]()]', ' ', text).strip())]
    if len(value) != 2:
        raise ValueError('two numbers are necessary, e.g. [0, 50]')
    return value

def parse_number(text):
    value = float(text)
    if value != value or abs(value) == float('inf'):
        raise ValueError('not a finite number')
    return int(value) if value.is_integer() and not re.search(r'[.eE]', str(text)) else value

def parse_int(text):
    value = float(text)
    if not value.is_integer():
        raise ValueError('an integer is necessary')
    return int(value)


#### ====================== Widgets ======================
class Tooltip:
    def __init__(self, widget, text):
        self.widget, self.text, self.top = widget, text, None
        for seq in ['<Enter>', '<Button-1>']:
            widget.bind(seq, self.show, add='+')
        for seq in ['<Leave>', '<Destroy>']:
            widget.bind(seq, self.hide, add='+')

    def show(self, event=None):
        if self.top is not None: return
        self.top = tk.Toplevel(self.widget)
        self.top.wm_overrideredirect(True)
        self.top.wm_geometry('+{:d}+{:d}'.format(self.widget.winfo_rootx() - 200, self.widget.winfo_rooty() + 22))
        tk.Label(self.top, text=self.text() if callable(self.text) else self.text, bg='#ffffe0', fg=FG, font='FluctanaFont', wraplength=420, justify='left', relief='solid', bd=1, padx=6, pady=4).pack()

    def hide(self, event=None):
        if self.top is not None:
            self.top.destroy()
            self.top = None


def separator(parent, title):
    # ------ title ------
    f = ttk.Frame(parent)
    f.columnconfigure((0, 2), weight=1)
    ttk.Separator(f).grid(row=0, column=0, sticky='ew')
    ttk.Label(f, text=title, style='Title.TLabel').grid(row=0, column=1, padx=6)
    ttk.Separator(f).grid(row=0, column=2, sticky='ew')
    f.pack(fill='x', pady=(4, 0))
    return f


def same_row(parent, weights=(1, 1), uniform=True):
    # frame with a grid of len(weights) columns; put a widget to each column by .grid(row=0, column=i, sticky='ew')
    f = ttk.Frame(parent)
    for i, w in enumerate(weights):
        f.columnconfigure(i, weight=w, uniform='col' if uniform else '')
    f.pack(fill='x')
    return f


class Field(ttk.Frame):
    """
    Base of Entry, ComboBox, and CheckBox. The value is saved in settings[key].
    default  : value set by the D button (the initial value is that of settings)
    callback : called with the old value after the value is changed
    """
    def __init__(self, parent, settings, key, label, default=None, help=None, callback=None):
        super().__init__(parent)
        self.settings, self.key, self.label = settings, key, label.strip()
        self.default, self.callback = default, callback
        self.columnconfigure(1, weight=1)

        self.make_widget(label)

        if default is not None:
            d = ttk.Label(self, text='D', cursor='hand2')
            d.grid(row=0, column=3, padx=(6, 4))
            d.bind('<Button-1>', lambda event: self.set(self.default))
            Tooltip(d, lambda: f'Set the default value : {self.default}')
        if help is not None:
            q = ttk.Label(self, text='?', cursor='question_arrow')
            q.grid(row=0, column=4, padx=(4, 6))
            Tooltip(q, help)

        self.refresh()

    def get(self):
        return self.settings[self.key]

    def set(self, value):
        old = self.get()
        self.settings[self.key] = list(value) if isinstance(value, list) else value
        self.refresh()
        if value != old and self.callback is not None:
            self.callback(old)

    def commit(self):
        """read the value from the widget"""


class Entry(Field):
    def __init__(self, parent, settings, key, label, parse=str, width=10, multiline=False, check=None, **kwargs):
        self.parse, self.width, self.multiline, self.check = parse, width, multiline, check
        super().__init__(parent, settings, key, label, **kwargs)

    def make_widget(self, label):
        self.var = tk.StringVar(self)
        if label.strip():
            ttk.Label(self, text=label + ' =').grid(row=0, column=0, padx=(4, 4))
        self.widget = ttk.Entry(self, textvariable=self.var, width=self.width, font='FluctanaFont')
        self.widget.grid(row=0, column=1, sticky='ew', pady=2)
        self.widget.bind('<Return>', lambda event: self.try_commit())
        self.widget.bind('<FocusOut>', lambda event: self.try_commit())
        self.widget.bind('<Escape>', lambda event: self.refresh())
        if self.multiline:
            ttk.Button(self, text='...', style='Small.TButton', command=self.edit).grid(row=0, column=2, padx=(4, 0))

    def refresh(self):
        self.var.set(str(self.get()))
        self.widget.configure(style='TEntry')

    def commit(self):
        text = self.var.get()
        if text == str(self.get()): # not changed
            self.widget.configure(style='TEntry')
            return
        try:
            value = self.parse(text)
            if self.check is not None: self.check(value)
        except (ValueError, SyntaxError, TypeError) as e:
            self.widget.configure(style='Error.TEntry')
            raise GuiError(f"Cannot read '{self.label or self.key}' = {text}\n{e}")
        self.set(value)

    def try_commit(self):
        try:
            self.commit()
        except GuiError as e:
            print(e)

    def edit(self):
        # multiline editor, one channel in one line
        opened = self.get()
        top = tk.Toplevel(self, bg=BG)
        top.title(self.label)
        top.transient(self.winfo_toplevel())
        buttons = ttk.Frame(top)
        buttons.pack(side='bottom', fill='x')
        text = tk.Text(top, width=40, height=20, font='FluctanaFont', bg='white', fg=FG, insertbackground=FG)
        scroll = ttk.Scrollbar(top, command=text.yview)
        text.configure(yscrollcommand=scroll.set)
        scroll.pack(side='right', fill='y')
        text.pack(side='left', fill='both', expand=True)
        text.insert('1.0', '\n'.join(parse_list(self.var.get())))

        def ok():
            if self.get() != opened: # e.g. by the channel selection figure
                top.destroy()
                raise GuiError(f"'{self.label}' was changed while the editor was open. Open it again.")
            self.var.set(str(parse_list(text.get('1.0', 'end'))))
            self.try_commit()
            top.destroy()

        ttk.Button(buttons, text='OK', command=ok).pack(side='left', fill='x', expand=True)
        ttk.Button(buttons, text='Cancel', command=top.destroy).pack(side='left', fill='x', expand=True)
        top.wait_visibility()
        top.grab_set() # no change of other widgets while it is open
        text.focus_set()
        return top, text, ok


class ComboBox(Field):
    def __init__(self, parent, settings, key, label, options, width=10, **kwargs):
        # options : {description : value}
        self.options, self.width = options, width
        super().__init__(parent, settings, key, label, **kwargs)

    def make_widget(self, label):
        self.var = tk.StringVar(self)
        ttk.Label(self, text=label + ' =').grid(row=0, column=0, padx=(4, 4))
        self.widget = ttk.Combobox(self, textvariable=self.var, values=list(self.options), width=self.width, state='readonly', font='FluctanaFont')
        self.widget.grid(row=0, column=1, sticky='ew', pady=2)
        self.widget.bind('<<ComboboxSelected>>', self.selected)

    def selected(self, event=None):
        self.widget.selection_clear()
        self.set(self.options[self.var.get()])

    def set_options(self, options):
        self.options = options
        self.widget.configure(values=list(options))

    def refresh(self):
        # compare types also : False (none) and 0 (mean) are different options
        value = self.get()
        self.var.set(next((d for d, v in self.options.items() if v == value and type(v) == type(value)), str(value)))


class CheckBox(Field):
    def make_widget(self, label):
        self.var = tk.BooleanVar(self)
        self.widget = ttk.Checkbutton(self, text=label, variable=self.var, command=lambda: self.set(bool(self.var.get())))
        self.widget.grid(row=0, column=0, columnspan=2, sticky='w', padx=(4, 4), pady=2)

    def refresh(self):
        self.var.set(bool(self.get()))


#### ====================== Figures ======================
class FigureNotebook(tk.Toplevel):
    """Window with one figure in each tab"""
    def __init__(self, root, title, size):
        super().__init__(root, bg=BG)
        self.title(title)
        width = min(size[0], self.winfo_screenwidth() - 40)
        height = min(size[1], self.winfo_screenheight() - 120)
        self.geometry('{:d}x{:d}'.format(int(width), int(height)))
        self.size = (width, height)
        self.notebook = ttk.Notebook(self)
        self.notebook.pack(fill='both', expand=True)
        self.figs = []

    def add_figure(self, label):
        frame = ttk.Frame(self.notebook)
        fig = Figure(figsize=(self.size[0]/100, (self.size[1] - 80)/100), dpi=100, facecolor='w')
        canvas = FigureCanvasTkAgg(fig, master=frame)
        toolbar = NavigationToolbar2Tk(canvas, frame)
        toolbar.pack(side='bottom', fill='x')
        canvas.get_tk_widget().pack(side='top', fill='both', expand=True)
        self.notebook.add(frame, text=label)
        self.figs.append(fig)
        return fig

    def draw(self):
        for fig in self.figs:
            fig.canvas.draw_idle()

    def is_open(self):
        return bool(self.winfo_exists())
