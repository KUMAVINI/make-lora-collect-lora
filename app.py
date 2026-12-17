"""MLCL desktop application. Uses only Python's standard library."""
from datetime import datetime
import os
import queue
import subprocess
import threading
import tkinter as tk
from tkinter import ttk, filedialog, messagebox
from tkinter.scrolledtext import ScrolledText

from project import DEFAULTS, LOCAL, MODES, ROOT, RUNS, engine, read, save, validate

BG, PANEL, INK, DIM, MINT, FIELD = "#10151e", "#192230", "#edf3fa", "#abbad0", "#75e0c0", "#0e1723"
SETTINGS = LOCAL / "settings.json"


class App(tk.Tk):
    def __init__(self):
        super().__init__()
        self.title("MLCL   /   Make LoRA · Collect LoRA")
        self.configure(bg=BG)
        self.geometry("1040x760")
        self.minsize(920, 740)
        self.option_add("*Font", "{Malgun Gothic} 10")
        style = ttk.Style(self)
        style.theme_use("clam")
        style.configure("TProgressbar", background=MINT, troughcolor=FIELD, borderwidth=0)
        self.settings = read(SETTINGS) if SETTINGS.exists() else {}
        self.mode = "llm"
        self.vars = {k: (tk.BooleanVar() if isinstance(v, bool) else tk.StringVar())
                     for k, v in DEFAULTS.items()}
        self.messages = queue.Queue()
        self.job = None
        self.active = False
        self.protocol("WM_DELETE_WINDOW", self.close)
        header = tk.Frame(self, bg=BG)
        header.pack(fill="x", padx=24, pady=(16, 10))
        self.label(header, "MLCL", 21, MINT, True).pack(side="left")
        self.label(header, "   /   Make LoRA   ·   Collect LoRA", 11, DIM).pack(side="left")
        self.button(header, "결과 폴더 열기 ↗", self.results).pack(side="right")
        self.button(header, "이전 작업 불러오기", self.restore).pack(side="right", padx=6)
        nav = tk.Frame(self, bg=BG)
        nav.pack(fill="x", padx=20)
        self.tabs = {}
        for mode, label in MODES.items():
            btn = self.button(nav, label, lambda m=mode: self.switch(m))
            btn.pack(side="left", expand=True, fill="x", padx=4)
            self.tabs[mode] = btn
        main = tk.Frame(self, bg=BG)
        main.pack(fill="both", expand=True, padx=24, pady=14)
        left = tk.Frame(main, bg=PANEL, padx=18, pady=12)
        left.place(relwidth=.58, relheight=1)
        right = tk.Frame(main, bg=PANEL, padx=16, pady=12)
        right.place(relx=.595, relwidth=.405, relheight=1)
        self.label(left, "01    프로젝트", 12, MINT, True).pack(anchor="w")
        self.row(left, "작업 이름", "name")
        self.row(left, "기본 모델", "model", True)
        self.row(left, "학습 데이터", "data", True)
        self.row(left, "기존 LoRA", "adapter", True)
        self.hint = self.label(left, "", 9, DIM)
        self.hint.configure(wraplength=450, justify="left")
        self.hint.pack(fill="x", pady=(5, 8))
        self.special = tk.Frame(left, bg=PANEL)
        self.special.pack(fill="x")
        self.nf = tk.Checkbutton(self.special, text="QLoRA  ·  NF4 4비트 로드 (CUDA)",
            variable=self.vars["nf4"], bg=PANEL, fg=INK, selectcolor=FIELD,
            activebackground=PANEL, activeforeground=MINT, highlightthickness=0)
        self.cap = self.row(self.special, "기본 캡션", "caption")
        self.aux = self.button(self.special, "ANIMA 보조 모델  ·  Qwen3 / VAE 설정", self.aux_settings)
        self.label(left, "02    학습 설정", 12, MINT, True).pack(anchor="w", pady=(12, 4))
        grid = tk.Frame(left, bg=PANEL)
        grid.pack(fill="x")
        grid.columnconfigure((0, 1), weight=1, uniform="half")
        for i, (key, title) in enumerate([("rank","랭크"), ("epochs","에포크"), ("lr","학습률"),
                                         ("accum","누적 횟수"), ("length","토큰 길이"),
                                         ("limit","최대 스텝"), ("interval","저장 간격")]):
            box = tk.Frame(grid, bg=PANEL)
            box.grid(row=i//2, column=i%2, sticky="ew", padx=(0, 6), pady=4)
            lab = self.label(box, title, 10, DIM)
            lab.configure(width=10)
            lab.pack(side="left")
            if key == "length":
                self.length = lab
            self.entry(box, key).pack(side="left", expand=True, fill="x", ipady=4)
        self.label(left, "최대 스텝 0 = 전체 학습    ·    저장 간격 0 = 중간 저장 끔", 9, DIM).pack(anchor="w", pady=8)
        bar = tk.Frame(left, bg=PANEL)
        bar.pack(side="bottom", fill="x")
        self.button(bar, "설정 확인", self.check).pack(side="left", fill="x", expand=True)
        self.start_btn = self.button(bar, "GPU 학습 시작  →", self.start, True)
        self.start_btn.pack(side="left", fill="x", expand=True, padx=(8, 0))
        self.label(right, "03    학습 진행", 12, MINT, True).pack(anchor="w")
        self.state = self.label(right, "준비 중", 13, INK, True)
        self.state.pack(anchor="w", pady=(16, 8))
        self.progress = ttk.Progressbar(right, maximum=100)
        self.progress.pack(fill="x", pady=(0, 12))
        self.stop_btn = self.button(right, "저장 후 중지", self.stop)
        self.stop_btn.configure(state="disabled")
        self.stop_btn.pack(side="bottom", fill="x", pady=(12, 0))
        self.log = ScrolledText(right, wrap="word", width=30, height=10, bg=FIELD,
            fg=INK, relief="flat", font=("Malgun Gothic", 9), padx=10, pady=10, state="disabled")
        self.log.pack(fill="both", expand=True)
        self.switch(self.mode, initial=True)
        self.after(150, self.poll)

    def label(self, parent, text, size=10, color=INK, bold=False):
        return tk.Label(parent, text=text, bg=parent["bg"], fg=color, anchor="w",
                        font=("Malgun Gothic", size, "bold" if bold else "normal"))

    def button(self, parent, text, action, primary=False):
        return tk.Button(parent, text=text, command=action, relief="flat", bd=0, cursor="hand2",
                         padx=12, pady=8, bg=MINT if primary else "#293649", fg=BG if primary else INK,
                         activebackground="#9bebd2", activeforeground=BG)

    def entry(self, parent, key):
        return tk.Entry(parent, textvariable=self.vars[key], bg=FIELD, fg=INK,
                        insertbackground=INK, relief="flat", width=8)

    def row(self, parent, title, key, browse=False):
        row = tk.Frame(parent, bg=PANEL)
        row.pack(fill="x", pady=4)
        label = self.label(row, title, 10, DIM)
        label.configure(width=10)
        label.pack(side="left")
        if browse:
            for is_file, text in [(False, "폴더"), (True, "파일")]:
                if key == "adapter" and is_file:
                    text = "해제"
                b = self.button(row, text, lambda f=is_file: self.pick(key, f))
                b.configure(padx=6, pady=4)
                b.pack(side="right", padx=(4, 0))
        self.entry(row, key).pack(fill="x", expand=True, ipady=6)
        return row

    def aux_settings(self):
        dialog = tk.Toplevel(self)
        dialog.title("ANIMA 보조 모델")
        dialog.configure(bg=PANEL, padx=15, pady=12)
        dialog.transient(self)
        dialog.grab_set()
        dialog.geometry("680x185")
        for key, title in (("qwen", "Qwen3 0.6B"), ("vae", "Qwen Image VAE")):
            row = tk.Frame(dialog, bg=PANEL)
            row.pack(fill="x", pady=5)
            self.label(row, title, 10, DIM).pack(side="left", padx=5)
            self.button(row, "파일", lambda k=key: self.pick(k, True)).pack(side="right")
            self.entry(row, key).pack(fill="x", padx=8, ipady=5)
        self.button(dialog, "닫기", dialog.destroy, True).pack(pady=6)

    def pick(self, key, is_file):
        if key == "adapter" and is_file:
            self.vars[key].set("")
            return
        if is_file and key == "model" and self.mode == "llm":
            messagebox.showinfo("LLM", "config.json과 가중치가 함께 있는 폴더를 선택하세요.")
            return
        mask = "*.safetensors" if key in ("model", "qwen", "vae") else (
            "*.jsonl *.txt" if self.mode == "llm" else "*.png *.jpg *.jpeg *.webp")
        path = filedialog.askopenfilename(filetypes=[("지원 파일", mask)]) if is_file else filedialog.askdirectory()
        if path:
            self.vars[key].set(path)

    def remember(self):
        self.settings[self.mode] = {k:v.get() for k,v in self.vars.items()}
        save(SETTINGS, self.settings)

    def switch(self, mode, initial=False):
        if self.active:
            return
        if not initial:
            self.remember()
        self.mode = mode
        for k,b in self.tabs.items():
            b.configure(bg=MINT if k==mode else "#293649", fg=BG if k==mode else INK)
        for k,v in (DEFAULTS | self.settings.get(mode, {})).items():
            if k in self.vars:
                self.vars[k].set(v)
        llm = mode == "llm"
        self.nf.pack_forget()
        self.cap.pack_forget()
        self.aux.pack_forget()
        if llm:
            self.nf.pack(anchor="w")
        else:
            self.cap.pack(fill="x")
        self.length.configure(text="토큰 길이" if llm else "해상도")
        self.hint.configure(text="Hugging Face 모델 폴더  ·  UTF-8 TXT 또는 JSONL (text / messages)"
                            if llm else "Diffusers 폴더 또는 .safetensors  ·  이미지별 TXT가 없으면 기본 캡션 사용")
        if mode == "anima":
            self.aux.pack(fill="x", pady=2)
            self.hint.configure(text="ANIMA DiT .safetensors  ·  이미지별 TXT 또는 기본 캡션")
        self.state.configure(text="CUDA 전용  ·  대기 중" if engine(mode).is_file() else "학습 환경 설치 필요")
        self.progress["value"] = 0
        self.write(MODES[mode] + "\n" + ("PEFT 어댑터 폴더로 저장합니다." if llm else
                   "DiT LoRA · Qwen3 및 VAE는 동결합니다." if mode == "anima" else
                   "정사각형 중앙 크롭 · UNet LoRA를 safetensors로 저장합니다."))

    def write(self, line):
        self.log.configure(state="normal")
        self.log.insert("end", line.rstrip()+"\n")
        if int(self.log.index("end-1c").split(".")[0]) > 600:
            self.log.delete("1.0", "101.0")
        self.log.see("end")
        self.log.configure(state="disabled")

    def check(self):
        try:
            self.remember()
            if not engine(self.mode).is_file():
                raise ValueError("먼저 install.cmd로 해당 학습 환경을 설치하세요.")
            c, n = validate(dict(self.settings[self.mode], mode=self.mode))
            self.write(f"입력 확인 · 파일 {n:,}개 · 랭크 {c['rank']} · {c['epochs']} 에포크")
            return c
        except Exception as e:
            messagebox.showerror("설정 확인", str(e))

    def start(self):
        if self.active:
            return
        c = self.check()
        if not c:
            return
        self.job = RUNS / (datetime.now().strftime("%Y%m%d-%H%M%S-%f_") + c["name"].strip())
        save(self.job / "job.json", c)
        self.active = True
        self.progress["value"] = 0
        self.state.configure(text="모델 및 데이터 준비 중")
        self.start_btn.configure(state="disabled")
        self.stop_btn.configure(state="normal")
        self.write(str(self.job))
        threading.Thread(target=self.worker, args=(engine(self.mode), self.job), daemon=True).start()

    def worker(self, exe, job):
        code = 1
        try:
            with (job/"training.log").open("w", encoding="utf8") as log:
                p = subprocess.Popen([str(exe), "-u", "-X", "utf8", str(ROOT/"train.py"), str(job/"job.json")],
                    cwd=ROOT, stdout=subprocess.PIPE, stderr=subprocess.STDOUT, text=True,
                    encoding="utf8", errors="replace", creationflags=getattr(subprocess,"CREATE_NO_WINDOW",0))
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
                text = "저장 완료" if event == 0 else ("중지됨" if event==2 and (self.job/"STOP").exists() else "오류 · 로그 확인")
                self.state.configure(text=text)
                self.start_btn.configure(state="normal")
                self.stop_btn.configure(state="disabled")
                self.write(text)
            else:
                if event.startswith("STEP "):
                    done, total = map(int, event.split()[1].split("/"))
                    self.progress["value"] = 100*done/total
                    self.state.configure(text=f"{done:,} / {total:,} 스텝")
                self.write(event)
        self.after(150, self.poll)

    def stop(self):
        if self.active:
            (self.job/"STOP").touch()
            self.stop_btn.configure(state="disabled")
            self.write("중지 요청됨 · 다음 처리 경계에서 종료합니다.")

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
                raise ValueError("알 수 없는 작업입니다.")
            self.remember()
            self.settings[mode] = {k:v for k,v in c.items() if k in DEFAULTS}
            self.switch(mode, initial=True)
            self.job = source.parent
            self.write("설정 복원 완료 · 추가 학습할 경우 기존 LoRA 경로가 원하는 결과 폴더인지 확인하세요.")
        except Exception as error:
            messagebox.showerror("작업 불러오기", str(error))

    def results(self):
        RUNS.mkdir(exist_ok=True)
        path = self.job or RUNS
        if os.name == "nt":
            os.startfile(path)
        else:
            subprocess.Popen(["open" if os.sys.platform == "darwin" else "xdg-open", str(path)])

    def close(self):
        if self.active:
            messagebox.showinfo("학습 진행 중", "저장 후 중지를 누르고 작업이 끝나면 닫아 주세요.")
            return
        self.remember()
        self.destroy()


if __name__ == "__main__":
    App().mainloop()
