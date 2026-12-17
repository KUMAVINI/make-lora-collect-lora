"""MLCL desktop application. Uses only Python's standard library."""

from datetime import datetime
import i18n
from i18n import tr
import os
import queue
import subprocess
import threading
import tkinter as tk
from tkinter import ttk, filedialog, messagebox

from project import DEFAULTS, LOCAL, MODES, ROOT, RUNS, engine, read, save, validate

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
        self.geometry("1120x820")
        self.minsize(870, 620)
        self.settings = read(SETTINGS) if SETTINGS.exists() else {}
        i18n.select(self.settings.get("language"))
        self.mode = "llm"
        self.vars = {
            k: (tk.BooleanVar() if isinstance(v, bool) else tk.StringVar()) for k, v in DEFAULTS.items()
        }
        self.messages = queue.Queue()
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
        body.pack(fill="both", expand=True, padx=24, pady=(14, 20))
        body.columnconfigure(0, weight=58, uniform="cols")
        body.columnconfigure(1, weight=42, uniform="cols")
        body.rowconfigure(0, weight=1)
        form = tk.Frame(body, bg=PANEL)
        form.grid(row=0, column=0, sticky="nsew", padx=(0, 7))
        right = tk.Frame(body, bg=PANEL, padx=18, pady=16)
        right.grid(row=0, column=1, sticky="nsew", padx=(7, 0))
        bar = tk.Frame(form, bg=PANEL)
        bar.pack(side="bottom", fill="x", padx=18, pady=14)
        self.check_btn = self.button(bar, tr("check"), self.check)
        self.check_btn.pack(side="left")
        self.start_btn = self.button(bar, tr("start") + "   →", self.start, True)
        self.start_btn.pack(side="left", expand=True, fill="x", padx=(9, 0))
        self.scroll = tk.Canvas(form, bg=PANEL, highlightthickness=0, width=1, height=1)
        sb = ttk.Scrollbar(form, command=self.scroll.yview)
        sb.pack(side="right", fill="y")
        self.scroll.configure(yscrollcommand=sb.set)
        self.scroll.pack(fill="both", expand=True)
        left = tk.Frame(self.scroll, bg=PANEL, padx=16, pady=12)
        window = self.scroll.create_window(0, 0, window=left, anchor="nw")
        left.bind("<Configure>", lambda e: self.scroll.configure(scrollregion=self.scroll.bbox("all")))
        self.scroll.bind("<Configure>", lambda e: self.scroll.itemconfigure(window, width=e.width))
        self.label(left, "01    " + tr("project"), 12, MINT, True).pack(anchor="w", pady=(0, 6))
        for key in ("name", "model", "data", "adapter"):
            self.row(left, tr(key), key, key != "name")
        self.hint = self.label(left, "", 9, DIM)
        self.hint.configure(justify="left")
        self.hint.pack(fill="x", pady=6)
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
        tk.Frame(left, bg="#304055", height=1).pack(fill="x", pady=12)
        self.label(left, "02    " + tr("settings"), 12, MINT, True).pack(anchor="w")
        grid = tk.Frame(left, bg=PANEL)
        grid.pack(fill="x", pady=6)
        grid.columnconfigure((0, 1, 2), weight=1, uniform="third")
        for i, key in enumerate(("rank", "lr", "epochs", "length", "accum", "limit", "interval")):
            box = tk.Frame(grid, bg=PANEL)
            box.grid(row=i // 3, column=i % 3, sticky="ew", padx=(0, 8), pady=3)
            lab = self.label(box, tr(key), 9, DIM)
            lab.pack(anchor="w", pady=(0, 3))
            if key == "length":
                self.length = lab
            self.entry(box, key).pack(fill="x", ipady=5)
        zero = self.label(grid, tr("zero"), 9, DIM)
        zero.configure(justify="left")
        zero.grid(row=2, column=1, columnspan=2, sticky="ew", padx=5)
        grid.bind("<Configure>", lambda e: zero.configure(wraplength=max(100, e.width * 2 // 3 - 18)))
        self.hint.bind("<Configure>", lambda e: self.hint.configure(wraplength=max(100, e.width - 4)))
        self.label(right, "03    " + tr("progress"), 12, MINT, True).pack(anchor="w")
        line = tk.Frame(right, bg=PANEL)
        line.pack(fill="x", pady=(12, 6))
        self.percent = self.label(line, "0%", 20, INK, True)
        self.percent.pack(side="right")
        self.state = self.label(line, "", 12, INK, True)
        self.state.pack(side="left")
        self.progress = ttk.Progressbar(right, maximum=100)
        self.progress.pack(fill="x")
        stats = tk.Frame(right, bg=PANEL)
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
        self.label(right, tr("log"), 10, DIM, True).pack(anchor="w", pady=(14, 6))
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
        logscroll = ttk.Scrollbar(logs, command=self.log.yview)
        logscroll.pack(side="right", fill="y")
        self.log.configure(yscrollcommand=logscroll.set)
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
        self.state.config(text=tr(self.status), fg="#ffa69a" if self.status == "failed" else MINT)
        done, total, epoch, loss = self.samples[-1] if self.samples else (0, 1, 0, 0)
        pct = 100 * done / total
        self.progress["value"] = pct
        self.percent.config(text=f"{pct:.0f}%")
        values = (str(done), str(epoch), f"{loss:.5f}") if done else ("—",) * 3
        for label, value in zip(self.metrics, values):
            label.config(text=value)
        self.plot()
        self.stop_btn.config(state="normal" if self.active and self.status != "stopping" else "disabled")
        for btn in [self.start_btn, self.check_btn, self.restore_btn, *self.tabs.values()]:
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
        row.pack(fill="x", pady=4)
        label = self.label(row, title, 10, DIM)
        label.configure(width=13)
        label.pack(side="left")
        if browse:
            for is_file, text in [(False, tr("folder")), (True, tr("file"))]:
                if key == "model" and (
                    (self.mode == "llm" and is_file) or (self.mode == "anima" and not is_file)
                ):
                    continue
                if key == "adapter" and is_file:
                    text = tr("clear")
                b = self.button(row, text, lambda f=is_file: self.pick(key, f))
                b.configure(padx=6, pady=4)
                b.pack(side="right", padx=(4, 0))
        self.entry(row, key).pack(fill="x", expand=True, ipady=6)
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

    def pick(self, key, is_file):
        if key == "adapter" and is_file:
            self.vars[key].set("")
            return
        mask = (
            "*.safetensors"
            if key in ("model", "qwen", "vae")
            else ("*.jsonl *.txt" if self.mode == "llm" else "*.png *.jpg *.jpeg *.webp")
        )
        path = (
            filedialog.askopenfilename(filetypes=[(tr("supported"), mask)])
            if is_file
            else filedialog.askdirectory()
        )
        if path:
            self.vars[key].set(path)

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
            self.nf.pack(anchor="w")
        else:
            self.cap.pack(fill="x")
        self.length.configure(text=tr("length" if llm else "size"))
        self.hint.configure(text=tr("hint_" + (mode if mode in ("llm", "anima") else "image")))
        if mode == "anima":
            self.aux.pack(fill="x", pady=2)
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
            c, n = validate(dict(self.settings[self.mode], mode=self.mode))
            self.write(tr("checked", f"{n:,}", c["rank"], c["epochs"]))
            return c
        except Exception as e:
            messagebox.showerror(tr("check"), str(e))

    def start(self):
        if self.active:
            return
        c = self.check()
        if not c:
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
        except Exception as e:
            self.messages.put(str(e))
        finally:
            self.messages.put(code)

    def poll(self):
        for _ in range(100):
            if self.messages.empty():
                break
            event = self.messages.get()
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
        filename = filedialog.askopenfilename(initialdir=RUNS, filetypes=[("MLCL", "job.json")])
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
            self.settings[mode] = {k: v for k, v in c.items() if k in DEFAULTS}
            self.switch(mode, initial=True)
            self.job = source.parent
            self.write(tr("restored"))
        except Exception as error:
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
