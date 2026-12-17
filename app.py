"""MLCL desktop application. Uses only Python's standard library."""

import math
import os
import queue
import subprocess
import threading
import tkinter as tk
from datetime import datetime
from pathlib import Path
from tkinter import filedialog, messagebox, ttk

import i18n
import models
from i18n import tr
from project import (
    DEFAULTS,
    LOCAL,
    MODES,
    ROOT,
    RUNS,
    engine,
    files,
    read,
    save,
    validate,
)

BG, PANEL, INK, DIM, MINT, FIELD = "#10151e", "#192230", "#edf3fa", "#abbad0", "#75e0c0", "#0e1723"
SETTINGS = LOCAL / "settings.json"


class App(tk.Tk):
    def __init__(self):
        super().__init__()
        self.title("MLCL   /   Make LoRA · Collect LoRA")
        if os.name == "nt" and (LOCAL / "mlcl.ico").is_file():
            try:
                self.iconbitmap(default=str(LOCAL / "mlcl.ico"))
            except tk.TclError:
                pass
        self.configure(bg=BG)
        self.geometry(
            f"{min(1120, self.winfo_screenwidth() - 30)}x{min(820, self.winfo_screenheight() - 90)}"
        )
        self.minsize(870, 620)
        self.settings = read(SETTINGS) if SETTINGS.exists() else {}
        i18n.select(self.settings.get("language"))
        self.advanced = self.settings.get("advanced", False)
        self.hardware = models.gpu()
        self.model_size = 0
        self.guides = self.settings.setdefault("guides", {})
        self.data_count = None
        self.scan_id = 0
        self.mode = "llm"
        self.vars = {
            k: (tk.BooleanVar() if isinstance(v, bool) else tk.StringVar()) for k, v in DEFAULTS.items()
        }
        self.messages = queue.Queue()
        self.vars["data"].trace_add("write", self.schedule_scan)
        self.job = None
        self.active = False
        self.status = "ready"
        self.samples = []
        self.protocol("WM_DELETE_WINDOW", self.close)
        ttk.Style(self).theme_use("clam")
        self.layout()
        self.switch(self.mode, initial=True)
        self.after(150, self.poll)
        self.bind("<MouseWheel>", self.wheel)

    def layout(self):
        self.face = {"zh": "Microsoft YaHei UI", "ja": "Yu Gothic UI", "en": "Segoe UI"}.get(
            i18n.language, "Malgun Gothic"
        )
        self.option_add("*Font", "{" + self.face + "} 10")
        style = ttk.Style(self)
        style.configure("TProgressbar", background=MINT, troughcolor=FIELD, borderwidth=0, thickness=6)
        style.configure(
            "Vertical.TScrollbar",
            background="#344156",
            troughcolor=PANEL,
            borderwidth=0,
            arrowcolor=DIM,
            arrowsize=10,
        )
        header = tk.Frame(self, bg=BG)
        header.pack(fill="x", padx=24, pady=(15, 12))
        logo = tk.Canvas(header, width=38, height=36, bg=BG, highlightthickness=0)
        logo.pack(side="left")
        for i, color in enumerate((MINT, "#86baff", "#b6a2ff")):
            x = 2 + i * 9
            logo.create_polygon(x, 29, x + 6, 8, x + 13, 8, x + 7, 29, fill=color)
        self.label(header, "MLCL", 19, INK, True).pack(side="left")
        self.label(header, "   /   LoRA Studio", 11, DIM).pack(side="left")
        lang = tk.Menubutton(
            header,
            text=i18n.LANGS[i18n.language] + "  ▾",
            bg=PANEL,
            fg=INK,
            activebackground="#30415b",
            activeforeground=INK,
            padx=12,
            pady=7,
            cursor="hand2",
        )
        lang.pack(side="right", padx=(10, 0))
        menu = tk.Menu(lang, tearoff=False, bg=PANEL, fg=INK)
        for code, name in i18n.LANGS.items():
            menu.add_command(label=name, command=lambda k=code: self.translate(k))
        lang.config(menu=menu)
        self.button(header, tr("results") + "  ↗", self.results).pack(side="right")
        self.restore_btn = self.button(header, tr("restore"), self.restore)
        self.restore_btn.pack(side="right", padx=8)
        nav = tk.Frame(self, bg=BG)
        nav.pack(fill="x", padx=20)
        self.tabs = {}
        for i, key in enumerate(MODES):
            nav.columnconfigure(i, weight=1, uniform="tabs")
            text = (
                tr("text" if key == "llm" else "image")
                + "    /    "
                + ("SD 1.5" if key == "sd15" else key.upper())
            )
            btn = self.button(nav, text, lambda m=key: self.switch(m))
            btn.grid(row=0, column=i, sticky="ew", padx=4)
            self.tabs[key] = btn
        body = tk.Frame(self, bg=BG)
        body.pack(fill="both", expand=True, padx=24, pady=(10, 12))
        body.columnconfigure(0, weight=58, uniform="cols")
        body.columnconfigure(1, weight=42, uniform="cols")
        body.rowconfigure(0, weight=1)
        form = tk.Frame(body, bg=PANEL)
        form.grid(row=0, column=0, sticky="nsew", padx=(0, 7))
        right = tk.Frame(body, bg=PANEL, padx=18, pady=16)
        right.grid(row=0, column=1, sticky="nsew", padx=(7, 0))
        bar = tk.Frame(form, bg=PANEL)
        bar.pack(side="bottom", fill="x", padx=18, pady=9)
        self.check_btn = self.button(bar, tr("check"), self.check)
        self.check_btn.pack(side="left")
        self.start_btn = self.button(bar, tr("start") + "   →", self.start, True)
        self.start_btn.pack(side="left", expand=True, fill="x", padx=(9, 0))
        self.scroll = tk.Canvas(form, bg=PANEL, highlightthickness=0, width=1, height=1)
        self.scroll.pack(fill="both", expand=True)
        self.bind("<Next>", lambda e: self.scroll.yview_scroll(1, "pages"))
        self.bind("<Prior>", lambda e: self.scroll.yview_scroll(-1, "pages"))
        left = tk.Frame(self.scroll, bg=PANEL, padx=16, pady=7)
        window = self.scroll.create_window(0, 0, window=left, anchor="nw")
        left.bind("<Configure>", lambda e: self.scroll.configure(scrollregion=self.scroll.bbox("all")))
        self.scroll.bind("<Configure>", lambda e: self.scroll.itemconfigure(window, width=e.width))

        def section(n, title):
            row = tk.Frame(left, bg=PANEL)
            row.pack(fill="x", pady=(3, 3))
            self.label(row, "  " + n + "  ", 10, MINT, True).pack(side="left")
            row.winfo_children()[0].config(bg="#224039", pady=3)
            self.label(row, "  " + title, 12, INK, True).pack(side="left")
            return row

        first = section("01", tr("choice"))
        if self.mode == "llm":
            self.hub_btn = self.button(first, tr("openhub") + "   ↗", self.hub)
            self.hub_btn.configure(pady=4, fg="#ffce87")
            self.hub_btn.pack(side="right")
        self.row(left, tr("model"), "model", True)
        if self.mode == "llm":
            downloaded = sorted((LOCAL / "models").glob("*/config.json"))
            if downloaded:
                select = tk.Menubutton(
                    left,
                    text=tr("downloaded") + "  ▾",
                    bg=PANEL,
                    fg=MINT,
                    activebackground=FIELD,
                    activeforeground=MINT,
                    cursor="hand2",
                )
                menu = tk.Menu(select, tearoff=False)
                for cfg in downloaded:
                    menu.add_command(label=cfg.parent.name, command=lambda d=cfg.parent: self.choose(str(d)))
                select.configure(menu=menu)
                select.pack(in_=first, side="right")
        self.model_info = self.label(left, "", 9, DIM)
        self.model_info.pack(fill="x", pady=(1, 2))
        tk.Frame(left, bg="#304055", height=1).pack(fill="x", pady=3)
        section("02", tr("source"))
        self.row(left, tr("data"), "data", True)
        self.hint = self.label(left, "", 9, DIM)
        self.hint.pack(fill="x", pady=1)
        self.special = tk.Frame(left, bg=PANEL)
        self.special.pack(fill="x")
        self.nf = tk.Checkbutton(
            self.special,
            text="QLoRA    ·    " + tr("nf4"),
            variable=self.vars["nf4"],
            bg=PANEL,
            fg=INK,
            selectcolor=FIELD,
            activebackground=PANEL,
            activeforeground=MINT,
        )
        self.cap = self.row(self.special, tr("caption"), "caption")
        self.aux = self.button(self.special, tr("aux") + "   /   Qwen3 + VAE", self.aux_settings)
        tk.Frame(left, bg="#304055", height=1).pack(fill="x", pady=5)
        third = section("03", tr("review"))
        self.choices = []
        for advanced, key in [(True, "expert"), (False, "easy")]:
            b = self.button(
                third, tr(key), lambda flag=advanced: self.toggle() if flag != self.advanced else None
            )
            b.configure(pady=4, padx=10)
            b.pack(side="right", padx=(3, 0))
            self.choices.append((advanced, b))
        self.row(left, tr("name"), "name")
        self.hardware_card = tk.Frame(right, bg="#152b30", padx=10, pady=8)
        self.hardware_card.pack(fill="x", pady=(5, 2))
        self.gpu_label = self.label(self.hardware_card, "", 10, MINT, True)
        self.note = self.label(self.hardware_card, "", 9, DIM)
        self.guide = tk.Frame(left, bg=PANEL)
        self.options = {}
        for field, title, labels in [
            ("strength", "strength", ["light", "normal", "rich"]),
            ("span", "span", ["probe", "short", "allsteps"]),
            ("passes", "loops", ["1×", "2×", "3×"]),
            ("save", "saves", ["last", "25", "100"]),
        ]:
            strip = tk.Frame(self.guide, bg=PANEL)
            strip.pack(fill="x", pady=3)
            caption = self.label(strip, tr(title), 10, DIM)
            caption.config(width=13)
            caption.pack(side="left")
            buttons = tk.Frame(strip, bg=PANEL)
            buttons.pack(fill="x", expand=True)
            self.options[field] = []
            for i, label in enumerate(labels):
                text = label if "×" in label else tr("every", label) if label.isdigit() else tr(label)
                b = self.button(buttons, text, lambda f=field, v=i: self.select_option(f, v))
                b.config(padx=1, pady=5, font=(self.face, 9))
                buttons.columnconfigure(i, weight=1, uniform="option")
                b.grid(row=0, column=i, sticky="ew", padx=2)
                self.options[field].append(b)
        self.extras = tk.Frame(left, bg=PANEL)
        self.row(self.extras, tr("adapter"), "adapter", True)
        grid = tk.Frame(self.extras, bg=PANEL)
        grid.pack(fill="x", pady=2)
        grid.columnconfigure((0, 1, 2, 3), weight=1, uniform="quarter")
        for i, key in enumerate(("rank", "lr", "epochs", "length", "accum", "limit", "interval")):
            box = tk.Frame(grid, bg=PANEL)
            box.grid(row=i // 4, column=i % 4, sticky="ew", padx=(0, 8), pady=3)
            lab = self.label(box, tr(key), 9, DIM)
            lab.pack(anchor="w", pady=(0, 3))
            if key == "length":
                self.length = lab
            self.entry(box, key).pack(fill="x", ipady=5)
        self.preset_btn = self.button(grid, tr("auto"), self.apply_preset)
        self.preset_btn.configure(padx=0, pady=5, font=(self.face, 9))
        self.preset_btn.grid(row=1, column=3, sticky="sew", padx=(0, 8), pady=3)
        zero = self.label(self.extras, tr("zero"), 9, DIM)
        zero.pack(fill="x")
        zero.configure(justify="left")
        zero.bind("<Configure>", lambda e: zero.configure(wraplength=max(100, e.width - 10)))
        for widget in (self.note, self.model_info, self.gpu_label, self.hint):
            widget.configure(justify="left")
            widget.bind("<Configure>", lambda e, w=widget: w.configure(wraplength=max(100, e.width - 8)))
        self.plan_frame = tk.Frame(right, bg=PANEL)
        self.plan_frame.pack(fill="x", pady=6)
        self.label(self.plan_frame, tr("plan"), 11, MINT, True).pack(anchor="w", pady=3)
        self.plan_rows = []
        for k in range(3):
            w = self.label(self.plan_frame, "", 10, INK, k == 0)
            w.pack(fill="x", pady=2)
            w.configure(justify="left")
            w.bind("<Configure>", lambda e, lab=w: lab.configure(wraplength=max(100, e.width - 6)))
            self.plan_rows.append(w)
        self.help = self.label(self.plan_frame, "", 9, DIM)
        self.help.config(justify="left")
        self.help.pack(fill="x", pady=5)
        self.help.bind("<Configure>", lambda e: self.help.config(wraplength=max(100, e.width - 6)))
        self.progress_title = self.label(right, "●   " + tr("progress"), 12, MINT, True)
        self.progress_title.pack(anchor="w")
        line = tk.Frame(right, bg=PANEL)
        line.pack(fill="x", pady=(12, 6))
        self.percent = self.label(line, "0%", 20, INK, True)
        self.percent.pack(side="right")
        self.state = self.label(line, "", 12, INK, True)
        self.state.pack(side="left")
        self.progress = ttk.Progressbar(right, maximum=100)
        self.progress.pack(fill="x")
        stats = self.stats = tk.Frame(right, bg=PANEL)
        stats.pack(fill="x", pady=12)
        self.metrics = []
        for i, k in enumerate(("step", "epoch", "loss")):
            stats.columnconfigure(i, weight=1, uniform="stats")
            box = tk.Frame(stats, bg=FIELD, padx=8, pady=6)
            box.grid(row=0, column=i, sticky="ew", padx=(0, 4))
            self.label(box, tr(k), 9, DIM).pack(anchor="w")
            value = self.label(box, "—", 11, INK, True)
            value.pack(anchor="w")
            self.metrics.append(value)
        self.chart = tk.Canvas(right, height=100, bg=FIELD, highlightthickness=0)
        self.chart.pack(fill="x")
        self.chart.bind("<Configure>", lambda e: self.plot())
        self.log_title = self.label(right, tr("log"), 10, DIM, True)
        self.log_title.pack(anchor="w", pady=(7, 4))
        self.stop_btn = self.button(right, tr("stop"), self.stop)
        self.stop_btn.pack(side="bottom", fill="x", pady=(12, 0))
        logs = tk.Frame(right, bg=FIELD)
        logs.pack(fill="both", expand=True)
        self.log = tk.Text(
            logs,
            wrap="word",
            width=20,
            height=2,
            bg=FIELD,
            fg=INK,
            relief="flat",
            font=(self.face, 9),
            padx=10,
            pady=10,
            state="disabled",
        )
        self.log.pack(fill="both", expand=True)

    def wheel(self, event):
        if str(event.widget).startswith(str(self.scroll)) and self.scroll.yview() != (0.0, 1.0):
            self.scroll.yview_scroll(-int(event.delta / 120) * 3, "units")

    def translate(self, code):
        if code == i18n.language:
            return
        history = self.log.get("1.0", "end-1c")
        offset = self.scroll.yview()[0]
        self.settings["language"] = code
        self.remember()
        i18n.select(code)
        for widget in self.winfo_children():
            widget.destroy()
        self.layout()
        self.refresh()
        if history:
            self.write(history)
        self.update_idletasks()
        self.scroll.yview_moveto(offset)

    def plot(self):
        canvas = self.chart
        canvas.delete("all")
        w, h = canvas.winfo_width(), canvas.winfo_height()
        if not self.samples:
            canvas.create_text(
                w / 2, h / 2, text=tr("empty"), fill=DIM, font=(self.face, 9), width=max(10, w - 20)
            )
            return
        ys = [s[3] for s in self.samples]
        low, high = min(ys), max(ys)
        for y in (15, h / 2, h - 15):
            canvas.create_line(10, y, w - 10, y, fill="#253246", dash=(3, 4))
        pts = [
            (
                12 + i * (w - 24) / max(1, len(ys) - 1),
                h / 2 if high == low else 12 + (high - v) * (h - 24) / (high - low),
            )
            for i, v in enumerate(ys)
        ]
        if len(pts) > 1:
            canvas.create_line(*pts, fill=MINT, width=2)
        x, y = pts[-1]
        canvas.create_oval(x - 3, y - 3, x + 3, y + 3, fill=MINT, outline="")

    def render_status(self):
        show_plan = not self.advanced and not self.active and not self.samples
        if show_plan:
            self.chart.pack_forget()
            self.stats.pack_forget()
            self.stop_btn.pack_forget()
            if not self.plan_frame.winfo_manager():
                self.plan_frame.pack(fill="x", before=self.progress_title, pady=6)
        else:
            self.plan_frame.pack_forget()
            if not self.stats.winfo_manager():
                self.stats.pack(fill="x", pady=8, before=self.log_title)
            if not self.stop_btn.winfo_manager():
                self.stop_btn.pack(side="bottom", fill="x", pady=(8, 0), before=self.log_title)
            if not self.chart.winfo_manager():
                self.chart.pack(fill="x", before=self.log_title)
        self.state.config(text=tr(self.status), fg="#ffa69a" if self.status == "failed" else MINT)
        done, total, epoch, loss = self.samples[-1] if self.samples else (0, 1, 0, 0)
        pct = 100 * done / total
        self.progress["value"] = pct
        self.percent.config(text=f"{pct:.0f}%")
        values = (str(done), str(epoch), f"{loss:.5f}") if done else ("—",) * 3
        for label, value in zip(self.metrics, values):
            label.config(text=value)
        self.plot()
        for field, options in self.options.items():
            disabled = self.active or (field in ("passes", "save") and self.guided()["span"] == 0)
            for button in options:
                button.configure(state="disabled" if disabled else "normal")
        self.stop_btn.config(state="normal" if self.active and self.status != "stopping" else "disabled")
        if self.mode == "llm":
            self.hub_btn.config(state="disabled" if self.active else "normal")
        for btn in [
            self.start_btn,
            self.check_btn,
            self.restore_btn,
            *(b for _, b in self.choices),
            *self.tabs.values(),
        ]:
            btn.config(state="disabled" if self.active else "normal")

    def label(self, parent, text, size=10, color=INK, bold=False):
        return tk.Label(
            parent,
            text=text,
            bg=parent["bg"],
            fg=color,
            anchor="w",
            font=(self.face, size, "bold" if bold else "normal"),
        )

    def button(self, parent, text, action, primary=False):
        return tk.Button(
            parent,
            text=text,
            command=action,
            relief="flat",
            bd=0,
            cursor="hand2",
            padx=12,
            pady=8,
            bg=MINT if primary else "#293649",
            fg=BG if primary else INK,
            activebackground="#9bebd2",
            activeforeground=BG,
        )

    def entry(self, parent, key):
        return tk.Entry(
            parent,
            textvariable=self.vars[key],
            bg=FIELD,
            fg=INK,
            insertbackground=INK,
            relief="flat",
            width=8,
            highlightthickness=1,
            highlightbackground="#344056",
            highlightcolor=MINT,
        )

    def row(self, parent, title, key, browse=False):
        row = tk.Frame(parent, bg=PANEL)
        row.pack(fill="x", pady=2)
        label = self.label(row, title, 10, DIM)
        label.configure(width=13)
        label.pack(side="left")
        if browse:
            for is_file, text in [(False, tr("folder")), (True, tr("file"))]:
                if key == "model" and (self.mode == "anima" and not is_file):
                    continue
                if key == "adapter" and is_file:
                    text = tr("clear")
                b = self.button(row, text, lambda f=is_file: self.pick(key, f))
                b.configure(padx=6, pady=4)
                b.pack(side="right", padx=(4, 0))
        field = self.entry(row, key)
        field.pack(fill="x", expand=True, ipady=6)
        if key == "model":
            field.bind("<FocusOut>", lambda e: self.describe() if field.winfo_exists() else None)
            field.bind("<Return>", lambda e: self.choose(self.vars["model"].get()))
        return row

    def aux_settings(self):
        dialog = tk.Toplevel(self)
        dialog.title(tr("aux"))
        dialog.configure(bg=PANEL, padx=15, pady=12)
        dialog.transient(self)
        dialog.grab_set()
        dialog.geometry("680x185")
        for key, title in (("qwen", "Qwen3 0.6B"), ("vae", "Qwen Image VAE")):
            row = tk.Frame(dialog, bg=PANEL)
            row.pack(fill="x", pady=5)
            self.label(row, title, 10, DIM).pack(side="left", padx=5)
            self.button(row, tr("file"), lambda k=key: self.pick(k, True)).pack(side="right")
            self.entry(row, key).pack(fill="x", padx=8, ipady=5)
        self.button(dialog, tr("close"), dialog.destroy, True).pack(pady=6)

    def initial_dir(self, key):
        value = self.vars[key].get().strip().strip('"')
        if value:
            try:
                path = Path(value).expanduser().absolute()
            except (OSError, RuntimeError, ValueError):
                return None
            for candidate in (path, *path.parents):
                if candidate.is_dir():
                    return str(candidate.resolve())
        return None

    def pick(self, key, is_file):
        if key == "adapter" and is_file:
            self.vars[key].set("")
            return
        mask = (
            "*.safetensors"
            if key in ("model", "qwen", "vae")
            else ("*.jsonl *.txt" if self.mode == "llm" else "*.png *.jpg *.jpeg *.webp")
        )
        if key == "model" and self.mode == "llm":
            mask = "*.safetensors *.json *.gguf *.strata"
        initial = self.initial_dir(key)
        path = (
            filedialog.askopenfilename(initialdir=initial, filetypes=[(tr("supported"), mask)])
            if is_file
            else filedialog.askdirectory(initialdir=initial)
        )
        if path:
            if key == "model":
                self.choose(path)
            else:
                self.vars[key].set(path)

    def choose(self, path):
        if self.active:
            return
        try:
            mode, folder, _label, _size = models.inspect_model(path, self.mode)
        except Exception as e:  # noqa: BLE001 - report failures at the UI boundary
            self.vars["model"].set(path)
            self.describe()
            messagebox.showerror(tr("model"), str(e))
            return
        if mode != self.mode:
            self.switch(mode)
        self.vars["model"].set(str(folder))
        self.describe()
        self.remember()

    def describe(self):
        path = self.vars["model"].get()
        self.model_size = 0
        info = (
            tr("llm_tip")
            if self.mode == "llm"
            else tr("hint_" + ("anima" if self.mode == "anima" else "image"))
        )
        color = DIM
        if path.strip():
            try:
                mode, folder, label, size = models.inspect_model(path, self.mode)
                self.model_size = size
                info = label + "    /    " + folder.name + (f"    ·    {size:.1f} GiB" if size else "")
                color = MINT if mode == self.mode else "#ffc887"
            except Exception as e:  # noqa: BLE001 - report failures at the UI boundary
                info = str(e)
                color = "#ffc887"
        self.model_info.configure(text=info, fg=color)
        self.preview()

    def guided(self):
        return {"strength": 1, "passes": 0, "span": 2, "save": 2} | self.guides.get(self.mode, {})

    def select_option(self, field, value):
        if self.active:
            return
        self.guides.setdefault(self.mode, {})[field] = value
        if self.samples:
            self.samples.clear()
            self.status = "ready"
            self.render_status()
        self.preview()

    def schedule_scan(self, *args):
        self.scan_id += 1
        ticket = self.scan_id
        self.data_count = None
        self.after(220, lambda: self.scan(ticket))

    def scan(self, ticket):
        if ticket != self.scan_id:
            return
        self.preview()
        cfg = {"data": self.vars["data"].get().strip(), "mode": self.mode}
        if not cfg["data"] or Path(cfg["data"]).absolute().parent == Path(cfg["data"]).absolute():
            return

        def worker():
            try:
                count = len(files(cfg)) if Path(cfg["data"]).exists() else 0
            except OSError:
                count = 0
            self.messages.put(("count", ticket, count))

        threading.Thread(target=worker, daemon=True).start()

    def preset(self):
        cfg = models.recommend(self.mode, self.hardware[1], self.model_size)
        if self.advanced:
            return cfg
        opt = self.guided()
        if opt["strength"] == 0:
            cfg["rank"] = max(2, cfg["rank"] // 2)
            cfg["length"] = (
                max(128, cfg["length"] // 2) if self.mode == "llm" else max(256, cfg["length"] - 128)
            )
        if opt["strength"] == 2:
            cfg["rank"] *= 2
        cfg.update(
            epochs=opt["passes"] + 1, limit=(1, 50, 0)[opt["span"]], interval=(0, 25, 100)[opt["save"]]
        )
        if cfg["limit"] == 1:
            cfg.update(epochs=1, interval=0)
        return cfg

    def apply_preset(self):
        for key, value in self.preset().items():
            self.vars[key].set(value)
        self.preview()

    def preview(self):
        name, total, free = self.hardware
        cfg = self.preset()
        preset = tr(
            "summary",
            tr("length" if self.mode == "llm" else "size"),
            cfg["length"],
            cfg["rank"],
            cfg["epochs"],
            cfg["lr"],
        )
        if self.mode == "llm":
            preset = "NF4   ·   " + preset
        opt = self.guided()
        probe = cfg["limit"] == 1
        for field, buttons in self.options.items():
            for i, b in enumerate(buttons):
                disabled = probe and field in ("passes", "save")
                selected = (0 if disabled else opt[field]) == i
                b.config(
                    bg="#244b47" if selected else "#243043",
                    fg=MINT if selected else INK,
                    disabledforeground=DIM,
                    state="disabled" if disabled or self.active else "normal",
                )
        count = self.data_count
        work = tr("pick_data")
        if count == 0:
            work = tr("nofiles")
        elif count:
            steps = math.ceil(count / cfg["accum"]) * cfg["epochs"]
            estimate = (
                tr("after_tokens")
                if self.mode == "llm" and not probe
                else tr("estimate", min(steps, cfg["limit"] or steps))
            )
            work = tr("workload", count) + "   ·   " + estimate
        self.plan_rows[0].config(text=work)
        self.plan_rows[1].config(text=preset, font=(self.face, 9))
        self.plan_rows[2].config(
            text=tr("accum")
            + " "
            + str(cfg["accum"])
            + "   ·   "
            + tr("outtype")
            + "   /   "
            + ("PEFT" if self.mode == "llm" else "safetensors")
        )
        tip = tr(("weight", "balance", "detail")[opt["strength"]])
        self.help.config(text=tr("probe_tip") if probe else tip + " " + tr("repeat_tip"))
        warn = ""
        if total and self.mode == "llm" and self.model_size > total * 2:
            warn = tr("big")
        elif total and free < min(4, total * 0.4):
            warn = tr("low")
        self.warning = warn
        self.gpu_label.config(
            text=(f"{name}   ·   {tr('vram')} {free:.1f} / {total:.1f} GiB" if total else name)
        )
        self.note.config(text=warn, fg="#ffc887" if warn else DIM)

    def toggle(self):
        if self.active:
            return
        self.advanced = not self.advanced
        self.scroll.yview_moveto(0)
        self.settings["advanced"] = self.advanced
        self.remember()
        self.refresh()

    def hub(self):
        if self.active:
            return
        win = tk.Toplevel(self)
        win.title("Hugging Face   /   " + tr("openhub"))
        win.transient(self)
        win.config(bg=PANEL, padx=18, pady=16)
        win.geometry("680x475")
        win.grab_set()
        self.label(win, "Hugging Face    /    LLM", 14, MINT, True).pack(anchor="w")
        top = tk.Frame(win, bg=PANEL)
        top.pack(fill="x", pady=10)
        query = tk.StringVar(value="Qwen3")
        entry = self.entry(top, "model")
        entry.configure(textvariable=query)
        entry.pack(side="left", expand=True, fill="x", ipady=7)
        results = tk.Listbox(
            win,
            bg=FIELD,
            fg=INK,
            selectbackground="#245950",
            selectforeground=INK,
            activestyle="none",
            relief="flat",
            exportselection=False,
        )
        results.pack(fill="both", expand=True)
        note = self.label(win, tr("hubnote"), 9, DIM)
        note.configure(wraplength=610, justify="left")
        note.pack(fill="x", pady=8)
        bar = ttk.Progressbar(win, maximum=100)
        bar.pack(fill="x")
        bottom = tk.Frame(win, bg=PANEL)
        bottom.pack(fill="x", pady=(10, 0))
        events = queue.Queue()
        stop = threading.Event()
        tasks = []

        def run(kind, fn, *args):
            if tasks:
                return
            tasks.append(kind)
            find.config(state="disabled")
            get.config(state="disabled")
            note.config(text=tr("working"))
            bar["value"] = 0

            def task():
                try:
                    events.put((kind, fn(*args)))
                except Exception as exc:  # noqa: BLE001 - forward worker errors to the UI
                    events.put(("error", str(exc)))

            threading.Thread(target=task, daemon=True).start()

        def check():
            if results.curselection():
                run("plan", models.plan, results.get(results.curselection()[0]))

        def close():
            if tasks:
                stop.set()
                note.config(text=tr("stopping"))
            else:
                win.destroy()

        def poll():
            if not win.winfo_exists():
                return
            while not events.empty():
                kind, value = events.get()
                if kind == "progress":
                    bar["value"] = value
                    note.config(text=f"{value:.1f}%")
                    continue
                tasks.clear()
                if stop.is_set():
                    win.destroy()
                    return
                find.config(state="normal")
                get.config(state="normal")
                note.config(text=tr("hubnote"))
                if kind == "error":
                    messagebox.showerror("Hugging Face", value, parent=win)
                elif kind == "search":
                    results.delete(0, "end")
                    for item in value:
                        results.insert("end", item)
                    if value:
                        results.select_set(0)
                    else:
                        note.config(text=tr("emptyhub"))
                elif kind == "plan":
                    size = value[-1] / models.GIB
                    question = tr("confirm", value[0], f"{size:.2f}")
                    if self.hardware[1] and size > self.hardware[1] * 2:
                        question += "\n\n" + tr("big")
                    if messagebox.askyesno("Hugging Face", question, parent=win):
                        run(
                            "download",
                            models.download,
                            value,
                            stop,
                            lambda n, t: events.put(("progress", 100 * n / t)),
                        )
                elif kind == "download":
                    win.destroy()
                    self.choose(str(value))
                    return
            win.after(120, poll)

        find = self.button(top, tr("find"), lambda: run("search", models.search, query.get()))
        find.pack(side="right", padx=(8, 0))

        def details():
            if results.curselection():
                import webbrowser

                webbrowser.open(models.HUB + "/" + results.get(results.curselection()[0]))

        self.button(bottom, "Hugging Face  ↗", details).pack(side="left", padx=(0, 6))
        get = self.button(bottom, tr("get"), check, True)
        get.pack(side="right")
        self.button(bottom, tr("cancel"), close).pack(side="left")
        entry.bind("<Return>", lambda e: find.invoke())
        results.bind("<Double-Button-1>", lambda e: check())
        win.protocol("WM_DELETE_WINDOW", close)
        entry.focus_set()
        poll()

    def remember(self):
        self.settings[self.mode] = {k: v.get() for k, v in self.vars.items()}
        save(SETTINGS, self.settings)

    def switch(self, mode, initial=False):
        if self.active or (not initial and mode == self.mode):
            return
        if not initial:
            self.remember()
        if mode != self.mode:
            self.mode = mode
            for widget in self.winfo_children():
                widget.destroy()
            self.layout()
        for k, v in (DEFAULTS | self.settings.get(mode, {})).items():
            if k in self.vars:
                self.vars[k].set(v)
        self.samples.clear()
        self.status = "ready" if engine(mode).is_file() else "install"
        self.log.configure(state="normal")
        self.log.delete("1.0", "end")
        self.log.configure(state="disabled")
        self.refresh()
        self.scroll.yview_moveto(0)
        if self.status == "install":
            self.write(tr("need"))

    def refresh(self):
        mode = self.mode
        for k, b in self.tabs.items():
            b.configure(
                bg="#23423f" if k == mode else PANEL,
                fg=MINT if k == mode else DIM,
                disabledforeground=MINT if k == mode else DIM,
            )
        llm = mode == "llm"
        self.nf.pack_forget()
        self.cap.pack_forget()
        self.aux.pack_forget()
        if llm:
            if self.advanced:
                self.nf.pack(anchor="w")
        else:
            self.cap.pack(fill="x")
        self.length.configure(text=tr("length" if llm else "size"))
        self.hint.configure(
            text="UTF-8    /    TXT   ·   JSONL"
            if llm
            else tr("hint_anima" if mode == "anima" else "hint_image")
        )
        if mode == "anima":
            self.aux.pack(fill="x", pady=2)
        for advanced, b in self.choices:
            selected = advanced == self.advanced
            b.config(bg=MINT if selected else "#293649", fg=BG if selected else INK)
        self.extras.pack_forget()
        self.guide.pack_forget()
        for w in (self.gpu_label, self.note):
            w.pack_forget()
        self.gpu_label.pack(fill="x")
        if self.advanced:
            self.extras.pack(fill="x")
        else:
            self.guide.pack(fill="x", pady=(4, 0))
        self.note.pack(fill="x")
        self.describe()
        self.render_status()

    def write(self, line):
        self.log.configure(state="normal")
        self.log.insert("end", line.rstrip() + "\n")
        if int(self.log.index("end-1c").split(".")[0]) > 600:
            self.log.delete("1.0", "101.0")
        self.log.see("end")
        self.log.configure(state="disabled")

    def check(self):
        try:
            self.remember()
            if not engine(self.mode).is_file():
                raise ValueError(tr("need"))
            self.hardware = models.gpu()
            self.describe()
            cfg = dict(self.settings[self.mode], mode=self.mode)
            if cfg["model"].strip():
                detected, folder, _, _ = models.inspect_model(cfg["model"], self.mode)
                if detected != self.mode:
                    raise ValueError(tr("wrong") if detected == "anima" else tr("unsupported"))
                cfg["model"] = str(folder)
            if not self.advanced:
                cfg.update(self.preset(), adapter="")
            c, n = validate(cfg)
            self.write(tr("checked", f"{n:,}", c["rank"], c["epochs"]))
            return c
        except Exception as e:  # noqa: BLE001 - report failures at the UI boundary
            messagebox.showerror(tr("check"), str(e))

    def start(self):
        if self.active:
            return
        c = self.check()
        if not c:
            return
        if self.warning and not messagebox.askyesno(tr("review"), self.warning + "\n\n" + tr("go")):
            return
        self.job = RUNS / (datetime.now().strftime("%Y%m%d-%H%M%S-%f_") + c["name"].strip())
        save(self.job / "job.json", c)
        self.active = True
        self.samples.clear()
        self.status = "prepare"
        self.render_status()
        self.write(str(self.job))
        threading.Thread(target=self.worker, args=(engine(self.mode), self.job), daemon=True).start()

    def worker(self, exe, job):
        code = 1
        try:
            with (job / "training.log").open("w", encoding="utf8") as log:
                p = subprocess.Popen(
                    [str(exe), "-u", "-X", "utf8", str(ROOT / "train.py"), str(job / "job.json")],
                    cwd=ROOT,
                    env=dict(os.environ, MLCL_LANG=i18n.language),
                    stdout=subprocess.PIPE,
                    stderr=subprocess.STDOUT,
                    text=True,
                    encoding="utf8",
                    errors="replace",
                    creationflags=getattr(subprocess, "CREATE_NO_WINDOW", 0),
                )
                for line in p.stdout:
                    log.write(line)
                    log.flush()
                    self.messages.put(line)
                code = p.wait()
        except Exception as e:  # noqa: BLE001 - report failures at the UI boundary
            self.messages.put(str(e))
        finally:
            self.messages.put(code)

    def poll(self):
        for _ in range(100):
            if self.messages.empty():
                break
            event = self.messages.get()
            if isinstance(event, tuple):
                _, ticket, count = event
                if ticket == self.scan_id:
                    self.data_count = count
                    self.preview()
                continue
            if isinstance(event, int):
                self.active = False
                self.status = (
                    "done"
                    if event == 0
                    else ("stopped" if event == 2 and (self.job / "STOP").exists() else "failed")
                )
                self.render_status()
                self.write(tr(self.status))
            else:
                if event.startswith("STEP "):
                    fields = event.split()
                    try:
                        done, total = map(int, fields[1].split("/"))
                        epoch, loss = int(fields[4]), float(fields[-1])
                        if 0 < done <= total:
                            self.samples.append((done, total, epoch, loss))
                            self.samples = self.samples[-150:]
                            if self.status != "stopping":
                                self.status = "running"
                            event = f"{tr('step')} {done}/{total} · {tr('epoch')} {epoch} · {tr('loss')} {loss:.5f}"
                            self.render_status()
                    except (ValueError, IndexError):
                        pass
                self.write(tr("saved") if event.strip() == "SAVED final" else event)
        self.after(150, self.poll)

    def stop(self):
        if self.active:
            (self.job / "STOP").touch()
            self.status = "stopping"
            self.render_status()
            self.write(tr("stopping"))

    def restore(self):
        if self.active:
            return
        RUNS.mkdir(exist_ok=True)
        filename = filedialog.askopenfilename(
            initialdir=self.job if self.job and self.job.is_dir() else RUNS, filetypes=[("MLCL", "job.json")]
        )
        if not filename:
            return
        try:
            from pathlib import Path

            source = Path(filename)
            c = read(source)
            mode = c.pop("mode")
            if mode not in MODES:
                raise ValueError(tr("unsupported"))
            self.remember()
            self.advanced = True
            self.settings["advanced"] = True
            self.settings[mode] = {k: v for k, v in c.items() if k in DEFAULTS}
            self.switch(mode, initial=True)
            self.job = source.parent
            self.write(tr("restored"))
        except (OSError, ValueError, KeyError, TypeError, AttributeError, tk.TclError) as error:
            messagebox.showerror(tr("restore"), str(error))

    def results(self):
        RUNS.mkdir(exist_ok=True)
        path = self.job or RUNS
        if os.name == "nt":
            os.startfile(path)
        else:
            subprocess.Popen(["open" if os.sys.platform == "darwin" else "xdg-open", str(path)])

    def close(self):
        if self.active:
            messagebox.showinfo(tr("running"), tr("wait"))
            return
        self.remember()
        self.destroy()


if __name__ == "__main__":
    App().mainloop()
