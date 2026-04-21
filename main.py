"""
main.py
─────────────────────────────────────────────────────────────────────────────
Adaptive Multi-Layer Secure Steganography System
GUI Application – Tkinter dark-themed cybersecurity aesthetic

Layout:
  ┌──────────────────────────────────────────────────────┐
  │  HEADER (title + subtitle)                           │
  ├────────────────┬─────────────────────────────────────┤
  │  LEFT PANEL    │  RIGHT PANEL                        │
  │  • Image drop  │  • Tabbed: Embed / Extract /        │
  │  • Preview     │    Steganalysis / Metrics           │
  │  • Info bar    │                                     │
  └────────────────┴─────────────────────────────────────┘
─────────────────────────────────────────────────────────────────────────────
"""

import sys
import os
import io
import math
import threading
import traceback
import tkinter as tk
from tkinter import ttk, filedialog, messagebox
from pathlib import Path

import numpy as np
import cv2
from PIL import Image, ImageTk, ImageDraw, ImageFilter

# ── Project modules ───────────────────────────────────────────────────────────
sys.path.insert(0, os.path.dirname(__file__))
import encryption
import stego_lsb
import stego_dct
import steganalysis as stegan
import metrics as met


# ══════════════════════════════════════════════════════════════════════════════
# DESIGN TOKENS  (dark cyber palette)
# ══════════════════════════════════════════════════════════════════════════════
BG_DEEP   = "#0a0c12"   # near-black background
BG_PANEL  = "#10141f"   # panel background
BG_CARD   = "#151a27"   # card / inner widget background
BG_HOVER  = "#1c2235"   # hover state
ACCENT    = "#00e5ff"   # electric cyan – primary accent
ACCENT2   = "#7b2fff"   # electric violet – secondary
ACCENT3   = "#ff2d6e"   # hot pink – warning / danger
GREEN_OK  = "#00e676"   # success / safe
YELLOW    = "#ffd740"   # caution / moderate
TEXT_HI   = "#e8eaf6"   # high emphasis text
TEXT_MED  = "#7986cb"   # medium emphasis
TEXT_LOW  = "#37474f"   # low emphasis / disabled
BORDER    = "#1e2a3a"   # border / separator

FONT_TITLE  = ("Courier New", 22, "bold")
FONT_SUB    = ("Courier New", 10)
FONT_LABEL  = ("Courier New", 9, "bold")
FONT_BODY   = ("Courier New", 9)
FONT_MONO   = ("Courier New", 8)
FONT_BIG    = ("Courier New", 14, "bold")

BTN_RADIUS  = 6
PAD         = 12


# ══════════════════════════════════════════════════════════════════════════════
# Utilities
# ══════════════════════════════════════════════════════════════════════════════

def np_to_photoimage(arr: np.ndarray, max_size=(380, 280)) -> ImageTk.PhotoImage:
    img = Image.fromarray(arr.astype(np.uint8))
    img.thumbnail(max_size, Image.LANCZOS)
    return ImageTk.PhotoImage(img)


def load_image_rgb(path: str) -> np.ndarray:
    img = cv2.imread(path, cv2.IMREAD_COLOR)
    if img is None:
        raise ValueError(f"Cannot read image: {path}")
    return cv2.cvtColor(img, cv2.COLOR_BGR2RGB)


def save_image_rgb(arr: np.ndarray, path: str):
    bgr = cv2.cvtColor(arr, cv2.COLOR_RGB2BGR)
    cv2.imwrite(path, bgr)


def generate_sample_image(size=(512, 512)) -> np.ndarray:
    """Generate a rich synthetic test image when no file is provided."""
    rng = np.random.default_rng(7)
    img = np.zeros((*size, 3), dtype=np.uint8)

    # Gradient background
    for i in range(size[0]):
        r = int(20  + 40  * i / size[0])
        g = int(10  + 20  * i / size[0])
        b = int(40  + 80  * i / size[0])
        img[i, :] = [r, g, b]

    # Noisy texture band (high variance → more adaptive bits)
    noise = rng.integers(0, 80, (size[0] // 4, size[1], 3), dtype=np.uint8)
    img[size[0]//4 : size[0]//2] = np.clip(
        img[size[0]//4 : size[0]//2].astype(int) + noise, 0, 255
    ).astype(np.uint8)

    # Circles
    for _ in range(15):
        cx = rng.integers(50, size[1]-50)
        cy = rng.integers(50, size[0]-50)
        r  = rng.integers(10, 60)
        color = tuple(rng.integers(80, 220, 3).tolist())
        cv2.circle(img, (cx, cy), r, color, -1)

    return img


# ══════════════════════════════════════════════════════════════════════════════
# Custom styled widgets
# ══════════════════════════════════════════════════════════════════════════════

class CyberButton(tk.Canvas):
    """Flat rounded-rectangle button with hover glow effect."""
    def __init__(self, parent, text, command=None,
                 fg=BG_DEEP, bg=ACCENT, width=160, height=36, **kw):
        super().__init__(parent, width=width, height=height,
                         bg=BG_PANEL, highlightthickness=0, **kw)
        self._text    = text
        self._command = command
        self._bg      = bg
        self._fg      = fg
        self._width   = width
        self._height  = height
        self._draw()
        self.bind("<Enter>",    self._on_enter)
        self.bind("<Leave>",    self._on_leave)
        self.bind("<Button-1>", self._on_click)

    def _draw(self, hover=False):
        self.delete("all")
        col = self._bg
        if hover:
            # Lighten slightly
            r = min(255, int(col[1:3], 16) + 30)
            g = min(255, int(col[3:5], 16) + 30)
            b = min(255, int(col[5:7], 16) + 30)
            col = f"#{r:02x}{g:02x}{b:02x}"
        r = BTN_RADIUS
        w, h = self._width, self._height
        self.create_rectangle(r, 0, w-r, h, fill=col, outline="")
        self.create_rectangle(0, r, w, h-r, fill=col, outline="")
        for dx, dy in [(0,0),(w-2*r,0),(0,h-2*r),(w-2*r,h-2*r)]:
            self.create_arc(dx, dy, dx+2*r, dy+2*r,
                            start=[0,90,270,180][[(0,0),(w-2*r,0),(0,h-2*r),(w-2*r,h-2*r)].index((dx,dy))],
                            extent=90, fill=col, outline="")
        self.create_text(w//2, h//2, text=self._text,
                         fill=self._fg, font=FONT_LABEL)

    def _on_enter(self, _):  self._draw(hover=True)
    def _on_leave(self, _):  self._draw(hover=False)
    def _on_click(self, _):
        if self._command:
            self._command()

    def config_text(self, text):
        self._text = text
        self._draw()


class GlowLabel(tk.Label):
    """Label with accent-coloured text."""
    def __init__(self, parent, text="", color=ACCENT, font=FONT_LABEL, **kw):
        super().__init__(parent, text=text, fg=color, bg=BG_PANEL,
                         font=font, **kw)


class SectionHeader(tk.Frame):
    """Coloured left-border section heading."""
    def __init__(self, parent, title, color=ACCENT, **kw):
        super().__init__(parent, bg=BG_PANEL, **kw)
        bar = tk.Frame(self, bg=color, width=3)
        bar.pack(side="left", fill="y", padx=(0, 8))
        tk.Label(self, text=title, fg=color, bg=BG_PANEL,
                 font=FONT_LABEL).pack(side="left", pady=4)


class MetricCard(tk.Frame):
    """Small card showing a labelled metric value."""
    def __init__(self, parent, label, value="—", color=ACCENT, **kw):
        super().__init__(parent, bg=BG_CARD,
                         highlightbackground=BORDER, highlightthickness=1, **kw)
        tk.Label(self, text=label, fg=TEXT_MED, bg=BG_CARD,
                 font=FONT_MONO).pack(pady=(6, 0))
        self._val_lbl = tk.Label(self, text=value, fg=color, bg=BG_CARD,
                                  font=("Courier New", 12, "bold"))
        self._val_lbl.pack(pady=(0, 6))

    def set(self, value, color=None):
        if color:
            self._val_lbl.config(fg=color)
        self._val_lbl.config(text=str(value))


class ScrolledText(tk.Frame):
    """Dark-themed scrollable text widget."""
    def __init__(self, parent, height=8, **kw):
        super().__init__(parent, bg=BG_CARD,
                         highlightbackground=BORDER, highlightthickness=1, **kw)
        self.text = tk.Text(self, height=height, bg=BG_CARD, fg=TEXT_HI,
                            font=FONT_MONO, insertbackground=ACCENT,
                            relief="flat", wrap="word", state="disabled",
                            selectbackground=ACCENT2, selectforeground=BG_DEEP)
        sb = tk.Scrollbar(self, command=self.text.yview, bg=BG_CARD,
                          troughcolor=BG_DEEP, relief="flat")
        self.text.config(yscrollcommand=sb.set)
        self.text.pack(side="left", fill="both", expand=True, padx=4, pady=4)
        sb.pack(side="right", fill="y")

    def set_content(self, content: str, tag_color=None):
        self.text.config(state="normal")
        self.text.delete("1.0", "end")
        self.text.insert("end", content)
        self.text.config(state="disabled")

    def append(self, line: str):
        self.text.config(state="normal")
        self.text.insert("end", line + "\n")
        self.text.see("end")
        self.text.config(state="disabled")


class ProgressBar(tk.Canvas):
    """Animated horizontal progress bar."""
    def __init__(self, parent, width=300, height=6, color=ACCENT, **kw):
        super().__init__(parent, width=width, height=height,
                         bg=BG_CARD, highlightthickness=0, **kw)
        self._bar_w = width
        self._bar_h = height
        self._color = color
        self._pct   = 0.0
        self._draw()

    def set(self, pct: float, color=None):
        self._pct = max(0.0, min(1.0, pct))
        if color:
            self._color = color
        self._draw()

    def _draw(self):
        self.delete("all")
        self.create_rectangle(0, 0, self._bar_w, self._bar_h, fill=BG_DEEP, outline="")
        filled = int(self._bar_w * self._pct)
        if filled > 0:
            self.create_rectangle(0, 0, filled, self._bar_h, fill=self._color, outline="")


class ProbabilityMeter(tk.Canvas):
    """Arc-style probability gauge."""
    def __init__(self, parent, size=120, **kw):
        super().__init__(parent, width=size, height=size//2 + 20,
                         bg=BG_CARD, highlightthickness=0, **kw)
        self._size = size
        self._prob = 0.0
        self._draw()

    def set(self, prob: float):
        self._prob = max(0.0, min(1.0, prob))
        self._draw()

    def _prob_color(self):
        if self._prob < 0.25:  return GREEN_OK
        if self._prob < 0.50:  return ACCENT
        if self._prob < 0.75:  return YELLOW
        return ACCENT3

    def _draw(self):
        self.delete("all")
        s = self._size
        pad = 10
        # Track arc
        self.create_arc(pad, pad, s-pad, s-pad+40,
                        start=0, extent=180, style="arc",
                        outline=BG_DEEP, width=10)
        # Filled arc
        extent = int(180 * self._prob)
        if extent > 0:
            self.create_arc(pad, pad, s-pad, s-pad+40,
                            start=180-extent, extent=extent, style="arc",
                            outline=self._prob_color(), width=10)
        # Text
        col = self._prob_color()
        self.create_text(s//2, s//2+10,
                         text=f"{self._prob*100:.1f}%",
                         fill=col, font=("Courier New", 14, "bold"))


# ══════════════════════════════════════════════════════════════════════════════
# Main Application
# ══════════════════════════════════════════════════════════════════════════════

class StegoApp(tk.Tk):
    def __init__(self):
        super().__init__()
        self.title("SecureSteg – Adaptive Steganography System")
        self.geometry("1200x820")
        self.minsize(1100, 750)
        self.configure(bg=BG_DEEP)

        # State
        self._cover_image    = None   # np.ndarray RGB
        self._stego_image    = None   # np.ndarray RGB
        self._cover_path     = None
        self._stego_path     = None
        self._last_payload   = None

        self._build_ui()
        self._load_sample_image()

    # ─── UI Construction ──────────────────────────────────────────────────────

    def _build_ui(self):
        self._build_header()
        body = tk.Frame(self, bg=BG_DEEP)
        body.pack(fill="both", expand=True, padx=PAD, pady=(0, PAD))
        body.columnconfigure(0, weight=0)
        body.columnconfigure(1, weight=1)
        body.rowconfigure(0, weight=1)

        self._build_left_panel(body)
        self._build_right_panel(body)
        self._build_statusbar()

    def _build_header(self):
        hdr = tk.Frame(self, bg=BG_PANEL,
                       highlightbackground=ACCENT, highlightthickness=1)
        hdr.pack(fill="x", padx=PAD, pady=(PAD, 8))

        # Left: logo-ish text
        left = tk.Frame(hdr, bg=BG_PANEL)
        left.pack(side="left", padx=16, pady=10)

        tk.Label(left, text="◈  SECURESTEG",
                 fg=ACCENT, bg=BG_PANEL, font=FONT_TITLE).pack(anchor="w")
        tk.Label(left,
                 text="Adaptive Multi-Layer Steganography  |  AES-256  |  LSB + DCT  |  Steganalysis",
                 fg=TEXT_MED, bg=BG_PANEL, font=FONT_SUB).pack(anchor="w")

        # Right: mode badge
        right = tk.Frame(hdr, bg=BG_PANEL)
        right.pack(side="right", padx=16)
        self._mode_var = tk.StringVar(value="LSB")
        for mode, col in [("LSB", ACCENT), ("DCT", ACCENT2)]:
            tk.Radiobutton(
                right, text=f" {mode} Mode", variable=self._mode_var, value=mode,
                fg=col, bg=BG_PANEL, selectcolor=BG_CARD,
                activebackground=BG_PANEL, activeforeground=col,
                font=FONT_LABEL, indicatoron=True
            ).pack(anchor="e")

    def _build_left_panel(self, parent):
        lp = tk.Frame(parent, bg=BG_PANEL, width=420,
                      highlightbackground=BORDER, highlightthickness=1)
        lp.grid(row=0, column=0, sticky="nsew", padx=(0, 8))
        lp.pack_propagate(False)

        SectionHeader(lp, "IMAGE WORKSPACE", ACCENT).pack(fill="x", padx=8, pady=(8,4))

        # Button row
        btn_row = tk.Frame(lp, bg=BG_PANEL)
        btn_row.pack(fill="x", padx=8, pady=4)
        CyberButton(btn_row, "⊕ Load Image",   command=self._load_image,
                    bg=ACCENT,  width=130).pack(side="left", padx=2)
        CyberButton(btn_row, "⊕ Sample Image", command=self._load_sample_image,
                    bg=ACCENT2, width=130).pack(side="left", padx=2)

        # Cover image canvas
        SectionHeader(lp, "COVER IMAGE", TEXT_MED).pack(fill="x", padx=8, pady=(8,2))
        self._cover_canvas = tk.Label(lp, bg=BG_CARD,
                                      highlightbackground=BORDER, highlightthickness=1,
                                      text="No image loaded", fg=TEXT_LOW, font=FONT_BODY)
        self._cover_canvas.pack(fill="x", padx=8, pady=2, ipady=4)

        # Stego image canvas
        SectionHeader(lp, "STEGO IMAGE", ACCENT2).pack(fill="x", padx=8, pady=(8,2))
        self._stego_canvas = tk.Label(lp, bg=BG_CARD,
                                      highlightbackground=BORDER, highlightthickness=1,
                                      text="No stego image yet", fg=TEXT_LOW, font=FONT_BODY)
        self._stego_canvas.pack(fill="x", padx=8, pady=2, ipady=4)

        # Image info
        self._img_info_var = tk.StringVar(value="Dimensions: —  |  Size: —  |  Channels: —")
        tk.Label(lp, textvariable=self._img_info_var, fg=TEXT_MED,
                 bg=BG_PANEL, font=FONT_MONO).pack(pady=4)

    def _build_right_panel(self, parent):
        rp = tk.Frame(parent, bg=BG_PANEL,
                      highlightbackground=BORDER, highlightthickness=1)
        rp.grid(row=0, column=1, sticky="nsew")

        notebook = ttk.Notebook(rp)
        style = ttk.Style()
        style.theme_use("default")
        style.configure("TNotebook",         background=BG_PANEL, borderwidth=0)
        style.configure("TNotebook.Tab",     background=BG_CARD,  foreground=TEXT_MED,
                         font=FONT_LABEL, padding=[14, 6])
        style.map("TNotebook.Tab",
                  background=[("selected", BG_HOVER)],
                  foreground=[("selected", ACCENT)])

        self._tab_embed    = tk.Frame(notebook, bg=BG_PANEL)
        self._tab_extract  = tk.Frame(notebook, bg=BG_PANEL)
        self._tab_steg     = tk.Frame(notebook, bg=BG_PANEL)
        self._tab_metrics  = tk.Frame(notebook, bg=BG_PANEL)

        notebook.add(self._tab_embed,   text="  ⬛ EMBED  ")
        notebook.add(self._tab_extract, text="  ⬜ EXTRACT  ")
        notebook.add(self._tab_steg,    text="  🔍 STEGANALYSIS  ")
        notebook.add(self._tab_metrics, text="  📊 METRICS  ")
        notebook.pack(fill="both", expand=True, padx=4, pady=4)

        self._build_embed_tab()
        self._build_extract_tab()
        self._build_steg_tab()
        self._build_metrics_tab()

    def _build_embed_tab(self):
        f = self._tab_embed
        SectionHeader(f, "MESSAGE & KEY INPUT", ACCENT).pack(fill="x", padx=12, pady=(12,4))

        # Message
        tk.Label(f, text="Secret Message:", fg=TEXT_MED, bg=BG_PANEL,
                 font=FONT_LABEL).pack(anchor="w", padx=12)
        self._msg_text = tk.Text(f, height=5, bg=BG_CARD, fg=TEXT_HI,
                                  font=FONT_BODY, insertbackground=ACCENT,
                                  relief="flat", wrap="word",
                                  highlightbackground=BORDER, highlightthickness=1)
        self._msg_text.pack(fill="x", padx=12, pady=(2, 8))

        # Password
        tk.Label(f, text="Encryption Password:", fg=TEXT_MED, bg=BG_PANEL,
                 font=FONT_LABEL).pack(anchor="w", padx=12)
        pw_row = tk.Frame(f, bg=BG_PANEL)
        pw_row.pack(fill="x", padx=12, pady=(2, 4))
        self._embed_pw_var = tk.StringVar()
        self._embed_pw_entry = tk.Entry(pw_row, textvariable=self._embed_pw_var,
                                         show="•", bg=BG_CARD, fg=TEXT_HI,
                                         insertbackground=ACCENT, relief="flat",
                                         font=FONT_BODY,
                                         highlightbackground=BORDER, highlightthickness=1)
        self._embed_pw_entry.pack(side="left", fill="x", expand=True)
        self._show_pw_var = tk.BooleanVar()
        tk.Checkbutton(pw_row, text="Show", variable=self._show_pw_var,
                       command=self._toggle_embed_pw, fg=TEXT_MED, bg=BG_PANEL,
                       selectcolor=BG_CARD, activebackground=BG_PANEL,
                       activeforeground=ACCENT, font=FONT_MONO).pack(side="left", padx=6)

        # Strength meter
        self._pw_strength_var = tk.StringVar(value="")
        tk.Label(f, textvariable=self._pw_strength_var,
                 fg=YELLOW, bg=BG_PANEL, font=FONT_MONO).pack(anchor="w", padx=12)
        self._embed_pw_var.trace_add("write", self._update_pw_strength)

        # Capacity indicator
        SectionHeader(f, "CAPACITY ANALYSIS", ACCENT2).pack(fill="x", padx=12, pady=(12,4))
        cap_frame = tk.Frame(f, bg=BG_PANEL)
        cap_frame.pack(fill="x", padx=12, pady=4)
        self._cap_label = tk.Label(cap_frame, text="Load an image to see capacity",
                                    fg=TEXT_MED, bg=BG_PANEL, font=FONT_MONO)
        self._cap_label.pack(anchor="w")
        self._cap_bar = ProgressBar(cap_frame, width=340, color=ACCENT)
        self._cap_bar.pack(anchor="w", pady=4)
        self._cap_used_label = tk.Label(cap_frame, text="", fg=ACCENT, bg=BG_PANEL,
                                         font=FONT_MONO)
        self._cap_used_label.pack(anchor="w")

        # Action
        SectionHeader(f, "EXECUTE", ACCENT).pack(fill="x", padx=12, pady=(12,4))
        embed_row = tk.Frame(f, bg=BG_PANEL)
        embed_row.pack(padx=12, pady=8)
        CyberButton(embed_row, "▶  EMBED MESSAGE", command=self._run_embed,
                    bg=ACCENT, fg=BG_DEEP, width=200, height=40).pack(side="left", padx=4)
        CyberButton(embed_row, "✕  CLEAR", command=self._clear_embed,
                    bg=ACCENT3, fg=TEXT_HI, width=100, height=40).pack(side="left", padx=4)
        CyberButton(embed_row, "💾 Save Stego Image", command=self._save_stego,
                    bg="#1a2a1a", fg=GREEN_OK, width=180, height=40).pack(side="left", padx=4)

        # Log
        SectionHeader(f, "OPERATION LOG", TEXT_MED).pack(fill="x", padx=12, pady=(8,2))
        self._embed_log = ScrolledText(f, height=6)
        self._embed_log.pack(fill="x", padx=12, pady=(0, 8))

    def _build_extract_tab(self):
        f = self._tab_extract
        SectionHeader(f, "LOAD STEGO IMAGE FOR EXTRACTION", ACCENT2).pack(fill="x", padx=12, pady=(12,4))

        btn_row = tk.Frame(f, bg=BG_PANEL)
        btn_row.pack(fill="x", padx=12, pady=4)
        CyberButton(btn_row, "📂 Load Stego File", command=self._load_stego_for_extract,
                    bg=ACCENT2, width=180).pack(side="left", padx=2)
        self._stego_source_label = tk.Label(btn_row, text="(or use image from embed tab)",
                                             fg=TEXT_MED, bg=BG_PANEL, font=FONT_MONO)
        self._stego_source_label.pack(side="left", padx=8)

        # Password
        tk.Label(f, text="Decryption Password:", fg=TEXT_MED, bg=BG_PANEL,
                 font=FONT_LABEL).pack(anchor="w", padx=12, pady=(12,0))
        pw_row = tk.Frame(f, bg=BG_PANEL)
        pw_row.pack(fill="x", padx=12, pady=(2, 8))
        self._extract_pw_var = tk.StringVar()
        self._extract_pw_entry = tk.Entry(pw_row, textvariable=self._extract_pw_var,
                                           show="•", bg=BG_CARD, fg=TEXT_HI,
                                           insertbackground=ACCENT, relief="flat",
                                           font=FONT_BODY,
                                           highlightbackground=BORDER, highlightthickness=1)
        self._extract_pw_entry.pack(side="left", fill="x", expand=True)
        self._show_ex_pw_var = tk.BooleanVar()
        tk.Checkbutton(pw_row, text="Show", variable=self._show_ex_pw_var,
                       command=self._toggle_extract_pw, fg=TEXT_MED, bg=BG_PANEL,
                       selectcolor=BG_CARD, activebackground=BG_PANEL,
                       activeforeground=ACCENT2, font=FONT_MONO).pack(side="left", padx=6)

        # Action
        SectionHeader(f, "EXECUTE", ACCENT2).pack(fill="x", padx=12, pady=(8,4))
        CyberButton(f, "▶  EXTRACT & DECRYPT", command=self._run_extract,
                    bg=ACCENT2, fg=TEXT_HI, width=220, height=40).pack(padx=12, pady=8)

        # Recovered message
        SectionHeader(f, "RECOVERED MESSAGE", GREEN_OK).pack(fill="x", padx=12, pady=(8,2))
        self._recovered_box = ScrolledText(f, height=6)
        self._recovered_box.pack(fill="x", padx=12, pady=(0,4))

        # Extract log
        SectionHeader(f, "OPERATION LOG", TEXT_MED).pack(fill="x", padx=12, pady=(8,2))
        self._extract_log = ScrolledText(f, height=5)
        self._extract_log.pack(fill="x", padx=12, pady=(0,8))

    def _build_steg_tab(self):
        f = self._tab_steg
        SectionHeader(f, "STEGANALYSIS ENGINE", ACCENT3).pack(fill="x", padx=12, pady=(12,4))

        opt_row = tk.Frame(f, bg=BG_PANEL)
        opt_row.pack(fill="x", padx=12, pady=4)
        tk.Label(opt_row, text="Target:", fg=TEXT_MED, bg=BG_PANEL,
                 font=FONT_LABEL).pack(side="left")
        self._analyze_target = tk.StringVar(value="cover")
        for val, lbl in [("cover","Cover Image"), ("stego","Stego Image")]:
            tk.Radiobutton(opt_row, text=lbl, variable=self._analyze_target, value=val,
                           fg=ACCENT3, bg=BG_PANEL, selectcolor=BG_CARD,
                           activebackground=BG_PANEL, font=FONT_LABEL).pack(side="left", padx=8)

        self._ml_var = tk.BooleanVar(value=True)
        tk.Checkbutton(opt_row, text="Include ML Classifier",
                       variable=self._ml_var,
                       fg=ACCENT, bg=BG_PANEL, selectcolor=BG_CARD,
                       activebackground=BG_PANEL, font=FONT_LABEL).pack(side="left", padx=16)

        CyberButton(f, "🔍  RUN STEGANALYSIS", command=self._run_steganalysis,
                    bg=ACCENT3, fg=TEXT_HI, width=220, height=38).pack(padx=12, pady=8)

        # Results grid
        SectionHeader(f, "DETECTION RESULTS", ACCENT3).pack(fill="x", padx=12, pady=(4,4))
        grid = tk.Frame(f, bg=BG_PANEL)
        grid.pack(fill="x", padx=12, pady=4)

        self._hist_meter  = self._make_steg_card(grid, "Histogram\nAnalysis",  0, 0)
        self._chi2_meter  = self._make_steg_card(grid, "Chi-Square\nAttack",   0, 1)
        self._entr_meter  = self._make_steg_card(grid, "Entropy\nAnalysis",    1, 0)
        self._ml_meter    = self._make_steg_card(grid, "ML\nClassifier",       1, 1)

        # Combined verdict
        vf = tk.Frame(f, bg=BG_CARD,
                      highlightbackground=BORDER, highlightthickness=1)
        vf.pack(fill="x", padx=12, pady=8)
        tk.Label(vf, text="COMBINED VERDICT", fg=TEXT_MED, bg=BG_CARD,
                 font=FONT_LABEL).pack(pady=(6,0))
        self._verdict_label = tk.Label(vf, text="Run analysis to see results",
                                        fg=ACCENT, bg=BG_CARD, font=FONT_BIG,
                                        wraplength=600)
        self._verdict_label.pack(pady=(0,8))
        self._combined_bar = ProgressBar(vf, width=560, color=ACCENT)
        self._combined_bar.pack(pady=(0,8))

        # Steg log
        SectionHeader(f, "DETAILED OUTPUT", TEXT_MED).pack(fill="x", padx=12, pady=(4,2))
        self._steg_log = ScrolledText(f, height=5)
        self._steg_log.pack(fill="x", padx=12, pady=(0,8))

    def _make_steg_card(self, parent, label, row, col):
        card = tk.Frame(parent, bg=BG_CARD,
                        highlightbackground=BORDER, highlightthickness=1)
        card.grid(row=row, column=col, padx=6, pady=6, sticky="nsew")
        parent.columnconfigure(col, weight=1)
        tk.Label(card, text=label, fg=TEXT_MED, bg=BG_CARD, font=FONT_LABEL).pack(pady=(8,0))
        meter = ProbabilityMeter(card, size=120)
        meter.pack(pady=4)
        lbl = tk.Label(card, text="—", fg=TEXT_LOW, bg=BG_CARD, font=FONT_MONO,
                       wraplength=200)
        lbl.pack(pady=(0,8))
        return (meter, lbl)

    def _build_metrics_tab(self):
        f = self._tab_metrics
        SectionHeader(f, "PERFORMANCE EVALUATION", YELLOW).pack(fill="x", padx=12, pady=(12,4))

        tk.Label(f, text="Compare image quality after embedding:",
                 fg=TEXT_MED, bg=BG_PANEL, font=FONT_BODY).pack(anchor="w", padx=12)

        CyberButton(f, "📊 COMPUTE METRICS", command=self._run_metrics,
                    bg=YELLOW, fg=BG_DEEP, width=200, height=38).pack(padx=12, pady=8)

        # Metric cards
        SectionHeader(f, "LSB MODE METRICS", ACCENT).pack(fill="x", padx=12, pady=(4,2))
        lsb_grid = tk.Frame(f, bg=BG_PANEL)
        lsb_grid.pack(fill="x", padx=12, pady=4)
        self._lsb_mse   = MetricCard(lsb_grid, "MSE",  color=ACCENT)
        self._lsb_psnr  = MetricCard(lsb_grid, "PSNR (dB)", color=ACCENT)
        self._lsb_ssim  = MetricCard(lsb_grid, "SSIM",  color=ACCENT)
        self._lsb_bpp   = MetricCard(lsb_grid, "BPP",   color=ACCENT)
        self._lsb_util  = MetricCard(lsb_grid, "Utilization",color=ACCENT)
        for i, card in enumerate([self._lsb_mse, self._lsb_psnr, self._lsb_ssim,
                                   self._lsb_bpp, self._lsb_util]):
            card.grid(row=0, column=i, padx=4, pady=2, sticky="ew")
            lsb_grid.columnconfigure(i, weight=1)

        SectionHeader(f, "DCT MODE METRICS", ACCENT2).pack(fill="x", padx=12, pady=(8,2))
        dct_grid = tk.Frame(f, bg=BG_PANEL)
        dct_grid.pack(fill="x", padx=12, pady=4)
        self._dct_mse   = MetricCard(dct_grid, "MSE",  color=ACCENT2)
        self._dct_psnr  = MetricCard(dct_grid, "PSNR (dB)", color=ACCENT2)
        self._dct_ssim  = MetricCard(dct_grid, "SSIM",  color=ACCENT2)
        self._dct_bpp   = MetricCard(dct_grid, "BPP",   color=ACCENT2)
        self._dct_util  = MetricCard(dct_grid, "Utilization",color=ACCENT2)
        for i, card in enumerate([self._dct_mse, self._dct_psnr, self._dct_ssim,
                                   self._dct_bpp, self._dct_util]):
            card.grid(row=0, column=i, padx=4, pady=2, sticky="ew")
            dct_grid.columnconfigure(i, weight=1)

        # Comparison chart (canvas bar chart)
        SectionHeader(f, "VISUAL COMPARISON", YELLOW).pack(fill="x", padx=12, pady=(8,2))
        self._chart_canvas = tk.Canvas(f, bg=BG_CARD, height=160,
                                        highlightbackground=BORDER, highlightthickness=1)
        self._chart_canvas.pack(fill="x", padx=12, pady=4)

        # Quality labels
        self._quality_lsb_lbl = tk.Label(f, text="LSB Quality: —",
                                          fg=ACCENT, bg=BG_PANEL, font=FONT_LABEL)
        self._quality_lsb_lbl.pack(anchor="w", padx=12)
        self._quality_dct_lbl = tk.Label(f, text="DCT Quality: —",
                                          fg=ACCENT2, bg=BG_PANEL, font=FONT_LABEL)
        self._quality_dct_lbl.pack(anchor="w", padx=12)

        # Metrics log
        SectionHeader(f, "FULL REPORT", TEXT_MED).pack(fill="x", padx=12, pady=(8,2))
        self._metrics_log = ScrolledText(f, height=5)
        self._metrics_log.pack(fill="x", padx=12, pady=(0,8))

    def _build_statusbar(self):
        sb = tk.Frame(self, bg=BG_CARD,
                      highlightbackground=ACCENT, highlightthickness=1)
        sb.pack(fill="x", padx=PAD, pady=(0, PAD))
        self._status_var = tk.StringVar(value="● Ready  |  Load an image to begin")
        tk.Label(sb, textvariable=self._status_var, fg=ACCENT, bg=BG_CARD,
                 font=FONT_MONO, anchor="w").pack(side="left", padx=10, pady=4)
        self._spinner_var = tk.StringVar(value="")
        tk.Label(sb, textvariable=self._spinner_var, fg=ACCENT2, bg=BG_CARD,
                 font=FONT_MONO).pack(side="right", padx=10)

    # ─── State helpers ─────────────────────────────────────────────────────────

    def _set_status(self, msg, color=ACCENT):
        self._status_var.set(f"● {msg}")

    def _log(self, widget, msg):
        widget.append(msg)

    def _show_cover(self):
        if self._cover_image is not None:
            ph = np_to_photoimage(self._cover_image, max_size=(380, 220))
            self._cover_canvas.config(image=ph, text="")
            self._cover_canvas._photo = ph
            h, w = self._cover_image.shape[:2]
            ch   = self._cover_image.shape[2] if self._cover_image.ndim == 3 else 1
            size = w * h * ch
            self._img_info_var.set(
                f"Dimensions: {w}×{h}  |  Channels: {ch}  |  Raw Size: {size//1024} KB"
            )
            self._update_capacity_bar()

    def _show_stego(self):
        if self._stego_image is not None:
            ph = np_to_photoimage(self._stego_image, max_size=(380, 220))
            self._stego_canvas.config(image=ph, text="")
            self._stego_canvas._photo = ph

    def _update_capacity_bar(self):
        if self._cover_image is None:
            return
        msg = self._msg_text.get("1.0", "end").strip()
        mode = self._mode_var.get()
        if mode == "LSB":
            h, w = self._cover_image.shape[:2]
            max_b = (h * w * 3 * 2) // 8  # ~2 bits/channel avg
            cap_str = f"Max ≈ {max_b} bytes  (LSB adaptive avg 2bpc)"
        else:
            cap_b = stego_dct.dct_capacity_bytes(self._cover_image)
            max_b = cap_b
            cap_str = f"Max ≈ {cap_b} bytes  (DCT mid-frequency)"
        self._cap_label.config(text=cap_str)
        if msg:
            used = len(msg.encode()) + 64  # rough estimate with AES overhead
            pct  = min(1.0, used / max(1, max_b))
            col  = GREEN_OK if pct < 0.5 else (YELLOW if pct < 0.85 else ACCENT3)
            self._cap_bar.set(pct, color=col)
            self._cap_used_label.config(
                text=f"Estimated usage: {used} / {max_b} bytes  ({pct*100:.1f}%)"
            )

    # ─── Image loading ─────────────────────────────────────────────────────────

    def _load_image(self):
        path = filedialog.askopenfilename(
            title="Select Cover Image",
            filetypes=[("Image files", "*.png *.bmp *.tiff *.tif *.jpg *.jpeg"),
                       ("All files", "*.*")]
        )
        if not path:
            return
        try:
            self._cover_image = load_image_rgb(path)
            self._cover_path  = path
            self._stego_image = None
            self._show_cover()
            self._stego_canvas.config(image="", text="No stego image yet")
            self._set_status(f"Loaded: {Path(path).name}")
        except Exception as e:
            messagebox.showerror("Load Error", str(e))

    def _load_sample_image(self):
        self._cover_image = generate_sample_image((512, 512))
        self._cover_path  = None
        self._stego_image = None
        self._show_cover()
        self._stego_canvas.config(image="", text="No stego image yet")
        self._set_status("Loaded synthetic sample image (512×512)")

    def _load_stego_for_extract(self):
        path = filedialog.askopenfilename(
            title="Select Stego Image",
            filetypes=[("PNG / BMP / TIFF", "*.png *.bmp *.tiff *.tif"),
                       ("All files", "*.*")]
        )
        if not path:
            return
        try:
            self._stego_image = load_image_rgb(path)
            self._stego_path  = path
            self._show_stego()
            self._stego_source_label.config(text=f"Loaded: {Path(path).name}")
            self._set_status(f"Stego image loaded: {Path(path).name}")
        except Exception as e:
            messagebox.showerror("Load Error", str(e))

    def _save_stego(self):
        if self._stego_image is None:
            messagebox.showwarning("Nothing to Save", "No stego image has been generated.")
            return
        path = filedialog.asksaveasfilename(
            title="Save Stego Image",
            defaultextension=".png",
            filetypes=[("PNG (lossless)", "*.png"),
                       ("BMP (lossless)", "*.bmp")]
        )
        if not path:
            return
        save_image_rgb(self._stego_image, path)
        self._set_status(f"Stego image saved: {Path(path).name}")
        messagebox.showinfo("Saved", f"Stego image saved to:\n{path}")

    # ─── Toggle password visibility ───────────────────────────────────────────

    def _toggle_embed_pw(self):
        self._embed_pw_entry.config(show="" if self._show_pw_var.get() else "•")

    def _toggle_extract_pw(self):
        self._extract_pw_entry.config(show="" if self._show_ex_pw_var.get() else "•")

    def _update_pw_strength(self, *_):
        pw = self._embed_pw_var.get()
        score = 0
        tips  = []
        if len(pw) >= 8:  score += 1
        else:              tips.append("≥8 chars")
        if any(c.isupper() for c in pw): score += 1
        else: tips.append("uppercase")
        if any(c.islower() for c in pw): score += 1
        else: tips.append("lowercase")
        if any(c.isdigit() for c in pw): score += 1
        else: tips.append("digit")
        if any(c in "!@#$%^&*()_+-=[]{}|;':\",./<>?" for c in pw): score += 1
        else: tips.append("symbol")
        labels = ["", "⬛ Weak", "⬛⬛ Fair", "⬛⬛⬛ Good", "⬛⬛⬛⬛ Strong", "⬛⬛⬛⬛⬛ Excellent"]
        colors = [TEXT_LOW, ACCENT3, YELLOW, YELLOW, GREEN_OK, GREEN_OK]
        self._pw_strength_var.set(labels[score] + (f"  (add: {', '.join(tips)})" if tips else ""))

    # ─── Embed ────────────────────────────────────────────────────────────────

    def _clear_embed(self):
        self._msg_text.delete("1.0", "end")
        self._embed_pw_var.set("")
        self._embed_log.set_content("")

    def _run_embed(self):
        if self._cover_image is None:
            messagebox.showwarning("No Image", "Please load a cover image first.")
            return
        message  = self._msg_text.get("1.0", "end").strip()
        password = self._embed_pw_var.get()
        mode     = self._mode_var.get()
        if not message:
            messagebox.showwarning("Empty Message", "Please enter a message to embed.")
            return
        if not password:
            messagebox.showwarning("No Password", "Please enter an encryption password.")
            return
        self._run_embed_thread(message, password, mode)

    def _run_embed_thread(self, message, password, mode):
        def task():
            try:
                log = self._embed_log
                self._log(log, f"[→] Starting {mode} embedding pipeline…")
                self._log(log, f"[→] Message length: {len(message)} chars")
                self._set_status("Encrypting message…")

                # Encrypt
                blob = encryption.encrypt_message(message, password)
                self._last_payload = blob
                self._log(log, f"[✔] AES-256 encrypted: {len(blob)} bytes")
                self._log(log, f"    Salt: {blob[:16].hex()[:20]}…")
                self._log(log, f"    IV  : {blob[16:32].hex()[:20]}…")

                # Derive seed
                salt = encryption.get_salt_from_blob(blob)
                seed = encryption.derive_seed(password, salt)
                self._log(log, f"[✔] Steg seed derived: {seed & 0xFFFF:04X}…")
                self._set_status("Embedding hidden data…")

                # Embed
                cover = self._cover_image.copy()
                if mode == "LSB":
                    stego = stego_lsb.embed_lsb(cover, blob, seed)
                else:
                    stego = stego_dct.embed_dct(cover, blob, seed)

                self._stego_image = stego
                self._log(log, f"[✔] Embedding complete ({mode} mode)")
                self._log(log, f"    Payload: {len(blob)} bytes embedded")

                # Update UI
                self.after(0, self._show_stego)
                self.after(0, lambda: self._set_status(
                    f"✔ Embedding successful | {mode} | {len(blob)} bytes hidden"))
                self._log(log, "[✔] Stego image ready. Use 'Save Stego Image' to export.")

            except Exception as e:
                err = str(e)
                self.after(0, lambda: self._log(self._embed_log, f"[✘] ERROR: {err}"))
                self.after(0, lambda: self._set_status(f"✘ Embedding failed: {err}"))
                self.after(0, lambda: messagebox.showerror("Embed Error", err))

        threading.Thread(target=task, daemon=True).start()

    # ─── Extract ──────────────────────────────────────────────────────────────

    def _run_extract(self):
        if self._stego_image is None:
            messagebox.showwarning("No Stego Image",
                "No stego image available. Embed first or load a stego file.")
            return
        password = self._extract_pw_var.get()
        mode     = self._mode_var.get()
        if not password:
            messagebox.showwarning("No Password", "Please enter the decryption password.")
            return
        self._run_extract_thread(password, mode)

    def _run_extract_thread(self, password, mode):
        def task():
            try:
                log = self._extract_log
                self._log(log, f"[→] Starting {mode} extraction pipeline…")
                self._set_status("Extracting hidden data…")

                stego = self._stego_image.copy()
                # We need the seed – derive a temporary one from a blank salt,
                # then re-derive after extracting the blob's salt
                # Strategy: extract raw blob → get salt → re-derive seed → re-extract
                # For LSB/DCT the salt is the FIRST 16 bytes of the blob, which
                # is the first thing embedded, so we can bootstrap:

                # Step 1: extract blob using a "scan" seed derived from password + zero salt
                # Actually: the salt is embedded INSIDE the payload. We embed the full blob
                # (salt+IV+cipher). So during extraction we get the blob back, parse the salt,
                # re-derive the seed, and confirm.

                # First pass: we use the seed derived from the password alone (no salt yet)
                # The salt-in-blob approach: seed is derived from password + blob[:16]
                # But we don't know blob[:16] before extracting…
                # Resolution used in embed: seed = derive_seed(password, blob_salt)
                # We embed the FULL blob (including its own salt at the front).
                # At extraction: we must extract ENOUGH to read the 16-byte salt, then
                # re-derive the seed. But the seed is needed TO extract!
                #
                # Solution: we use TWO-PASS extraction.
                # Pass 1: extract using seed = derive_seed(password, b'\x00'*16)
                # ← This won't work reliably.
                #
                # Better: we store the seed derivation as:
                #   seed = derive_seed(password, FIXED_SALT_FOR_SEED)
                # where FIXED_SALT_FOR_SEED = sha256(password)[:16]
                # This was the design used in embed (encryption.derive_seed uses the
                # blob salt).  We need to match.
                #
                # Actual solution: embed_lsb/embed_dct is called with a seed that was
                # derived from the blob salt. But we don't have the blob at extraction time.
                # → We change strategy: seed is derived from password ONLY (no salt),
                #   using a fixed internal salt "steg_layout".  This is safe because:
                #   - The blob itself is encrypted (AES-256); the seed only affects WHICH
                #     pixels carry data, not the data's security.
                #   - Security of the position randomisation depends on password secrecy.

                import hashlib, struct
                seed_raw = hashlib.pbkdf2_hmac(
                    "sha256",
                    (password + ":steg_seed").encode(),
                    b"steg_fixed_layout_salt_v1",
                    iterations=10_000,   # fewer iters for extraction speed; same in embed
                    dklen=8,
                )
                seed = struct.unpack(">Q", seed_raw)[0]

                self._log(log, f"[✔] Steg seed derived")
                self._set_status("Extracting bits…")

                if mode == "LSB":
                    blob = stego_lsb.extract_lsb(stego, seed)
                else:
                    blob = stego_dct.extract_dct(stego, seed)

                self._log(log, f"[✔] Raw blob extracted: {len(blob)} bytes")
                self._set_status("Decrypting…")

                plaintext = encryption.decrypt_message(blob, password)
                self._log(log, f"[✔] Decryption successful!")
                self._log(log, f"    Message length: {len(plaintext)} chars")

                # Display
                self.after(0, lambda: self._recovered_box.set_content(plaintext))
                self.after(0, lambda: self._set_status(
                    f"✔ Extraction successful | {len(plaintext)} chars recovered"))

            except Exception as e:
                err = str(e)
                self.after(0, lambda: self._log(self._extract_log, f"[✘] ERROR: {err}"))
                self.after(0, lambda: self._set_status(f"✘ Extraction failed: {err}"))
                self.after(0, lambda: messagebox.showerror("Extract Error", err))

        threading.Thread(target=task, daemon=True).start()

    # ─── Steganalysis ─────────────────────────────────────────────────────────

    def _run_steganalysis(self):
        target = self._analyze_target.get()
        img    = self._cover_image if target == "cover" else self._stego_image
        if img is None:
            messagebox.showwarning("No Image",
                f"No {'cover' if target=='cover' else 'stego'} image available.")
            return
        include_ml = self._ml_var.get()
        self._set_status("Running steganalysis…")
        threading.Thread(target=self._steg_task, args=(img, include_ml), daemon=True).start()

    def _steg_task(self, img, include_ml):
        try:
            results = stegan.full_steganalysis(img, include_ml=include_ml)

            def update():
                # Histogram
                hp = results["histogram"]["probability"]
                self._hist_meter[0].set(hp)
                self._hist_meter[1].config(
                    text=results["histogram"]["verdict"], fg=_prob_color(hp))

                # Chi-square
                cp = results["chi_square"]["probability"]
                self._chi2_meter[0].set(cp)
                self._chi2_meter[1].config(
                    text=f'χ²={results["chi_square"]["chi2_statistic"]:.1f}  p={results["chi_square"]["p_value"]:.4f}',
                    fg=_prob_color(cp))

                # Entropy
                ep = results["entropy"]["probability"]
                self._entr_meter[0].set(ep)
                self._entr_meter[1].config(
                    text=f'H={results["entropy"]["global_entropy"]:.2f}  LSB-H={results["entropy"]["lsb_plane_entropy"]:.2f}',
                    fg=_prob_color(ep))

                # ML
                mp = results["ml_classifier"]["probability"]
                self._ml_meter[0].set(mp)
                self._ml_meter[1].config(
                    text=results["ml_classifier"]["verdict"][:40], fg=_prob_color(mp))

                # Combined
                comb = results["combined_probability"]
                col  = _prob_color(comb)
                self._verdict_label.config(text=results["combined_verdict"], fg=col)
                self._combined_bar.set(comb, color=col)

                # Log
                log_lines = [
                    f"=== Steganalysis Report ===",
                    f"Target: {'Cover' if self._analyze_target.get()=='cover' else 'Stego'} Image",
                    f"",
                    f"[Histogram Analysis]",
                    f"  Probability : {results['histogram']['probability']}",
                    f"  Pair ratio  : {results['histogram']['pair_ratio']}",
                    f"  Verdict     : {results['histogram']['verdict']}",
                    f"",
                    f"[Chi-Square Attack]",
                    f"  Probability : {results['chi_square']['probability']}",
                    f"  χ² stat     : {results['chi_square']['chi2_statistic']}",
                    f"  p-value     : {results['chi_square']['p_value']}",
                    f"  DoF         : {results['chi_square']['degrees_of_freedom']}",
                    f"  Verdict     : {results['chi_square']['verdict']}",
                    f"",
                    f"[Entropy Analysis]",
                    f"  Probability     : {results['entropy']['probability']}",
                    f"  Global entropy  : {results['entropy']['global_entropy']}",
                    f"  LSB plane ent.  : {results['entropy']['lsb_plane_entropy']}",
                    f"  Local ent. mean : {results['entropy']['local_entropy_mean']}",
                    f"  Verdict         : {results['entropy']['verdict']}",
                    f"",
                    f"[ML Classifier]",
                    f"  Probability : {results['ml_classifier']['probability']}",
                    f"  Verdict     : {results['ml_classifier']['verdict']}",
                    f"",
                    f"[COMBINED RESULT]",
                    f"  Score   : {results['combined_probability']}",
                    f"  Verdict : {results['combined_verdict']}",
                ]
                self._steg_log.set_content("\n".join(log_lines))
                self._set_status(f"✔ Steganalysis complete | Score: {comb:.3f}")

            self.after(0, update)

        except Exception as e:
            self.after(0, lambda: messagebox.showerror("Steganalysis Error", str(e)))
            self.after(0, lambda: self._set_status(f"✘ Steganalysis failed"))

    # ─── Metrics ──────────────────────────────────────────────────────────────

    def _run_metrics(self):
        if self._cover_image is None:
            messagebox.showwarning("No Image", "Load a cover image first.")
            return
        if self._last_payload is None:
            messagebox.showwarning("No Payload",
                "Run an embed operation first so payload size is known.")
            return
        self._set_status("Computing metrics for both modes…")
        threading.Thread(target=self._metrics_task, daemon=True).start()

    def _metrics_task(self):
        try:
            cover   = self._cover_image.copy()
            payload = self._last_payload
            pw      = self._embed_pw_var.get() or self._extract_pw_var.get() or "metrics_test"
            mode    = self._mode_var.get()

            import hashlib, struct
            seed_raw = hashlib.pbkdf2_hmac(
                "sha256",
                (pw + ":steg_seed").encode(),
                b"steg_fixed_layout_salt_v1",
                iterations=10_000,
                dklen=8,
            )
            seed = struct.unpack(">Q", seed_raw)[0]

            self._log(self._metrics_log, "[→] Generating LSB stego image…")
            stego_lsb_img = stego_lsb.embed_lsb(cover.copy(), payload, seed)

            self._log(self._metrics_log, "[→] Generating DCT stego image…")
            stego_dct_img = stego_dct.embed_dct(cover.copy(), payload, seed)

            self._log(self._metrics_log, "[→] Computing metrics…")
            lsb_m = met.evaluate(cover, stego_lsb_img, len(payload), mode="lsb")
            dct_m = met.evaluate(cover, stego_dct_img, len(payload), mode="dct")

            def update():
                # LSB cards
                self._lsb_mse.set(f"{lsb_m['mse']:.4f}")
                psnr_v = lsb_m['psnr_db']
                self._lsb_psnr.set(str(psnr_v),
                    color=GREEN_OK if (isinstance(psnr_v, float) and psnr_v > 35) else YELLOW)
                self._lsb_ssim.set(f"{lsb_m['ssim']:.4f}",
                    color=GREEN_OK if lsb_m['ssim'] > 0.95 else YELLOW)
                self._lsb_bpp.set(f"{lsb_m['capacity']['bpp']:.5f}")
                self._lsb_util.set(f"{lsb_m['capacity']['utilization_pct']}%")
                self._quality_lsb_lbl.config(text=f"LSB Quality: {lsb_m['quality_label']}")

                # DCT cards
                self._dct_mse.set(f"{dct_m['mse']:.4f}")
                psnr_d = dct_m['psnr_db']
                self._dct_psnr.set(str(psnr_d),
                    color=GREEN_OK if (isinstance(psnr_d, float) and psnr_d > 35) else YELLOW)
                self._dct_ssim.set(f"{dct_m['ssim']:.4f}",
                    color=GREEN_OK if dct_m['ssim'] > 0.95 else YELLOW)
                self._dct_bpp.set(f"{dct_m['capacity']['bpp']:.5f}")
                self._dct_util.set(f"{dct_m['capacity']['utilization_pct']}%")
                self._quality_dct_lbl.config(text=f"DCT Quality: {dct_m['quality_label']}")

                # Bar chart
                self._draw_comparison_chart(lsb_m, dct_m)

                # Report
                lines = [
                    "=" * 55,
                    " STEGANOGRAPHY PERFORMANCE EVALUATION REPORT",
                    "=" * 55,
                    "",
                    f"{'Metric':<25} {'LSB':>12} {'DCT':>12}",
                    "-" * 50,
                    f"{'MSE':<25} {lsb_m['mse']:>12.4f} {dct_m['mse']:>12.4f}",
                    f"{'PSNR (dB)':<25} {str(lsb_m['psnr_db']):>12} {str(dct_m['psnr_db']):>12}",
                    f"{'SSIM':<25} {lsb_m['ssim']:>12.6f} {dct_m['ssim']:>12.6f}",
                    f"{'BPP':<25} {lsb_m['capacity']['bpp']:>12.6f} {dct_m['capacity']['bpp']:>12.6f}",
                    f"{'Utilization (%)':<25} {lsb_m['capacity']['utilization_pct']:>11}% {dct_m['capacity']['utilization_pct']:>11}%",
                    f"{'Max Capacity (bytes)':<25} {lsb_m['capacity']['max_capacity_bytes']:>12} {dct_m['capacity']['max_capacity_bytes']:>12}",
                    "-" * 50,
                    f"{'LSB Quality':<25} {lsb_m['quality_label']}",
                    f"{'DCT Quality':<25} {dct_m['quality_label']}",
                    "",
                    "Histogram Correlation:",
                    f"  LSB Red  : {lsb_m['histogram_correlation'].get('Red','—')}",
                    f"  LSB Green: {lsb_m['histogram_correlation'].get('Green','—')}",
                    f"  LSB Blue : {lsb_m['histogram_correlation'].get('Blue','—')}",
                    f"  DCT Red  : {dct_m['histogram_correlation'].get('Red','—')}",
                    f"  DCT Green: {dct_m['histogram_correlation'].get('Green','—')}",
                    f"  DCT Blue : {dct_m['histogram_correlation'].get('Blue','—')}",
                ]
                self._metrics_log.set_content("\n".join(lines))
                self._set_status("✔ Metrics computed for LSB and DCT modes")

            self.after(0, update)

        except Exception as e:
            self.after(0, lambda: messagebox.showerror("Metrics Error", str(e)))
            self.after(0, lambda: self._set_status("✘ Metrics computation failed"))

    def _draw_comparison_chart(self, lsb_m, dct_m):
        c = self._chart_canvas
        c.delete("all")
        W = c.winfo_width() or 560
        H = 160
        pad_l, pad_r, pad_t, pad_b = 60, 20, 20, 40

        bars = [
            ("PSNR\n(dB)", lsb_m["psnr_db"], dct_m["psnr_db"], 60),
            ("SSIM\n×100", lsb_m["ssim"]*100, dct_m["ssim"]*100, 100),
        ]

        c.create_rectangle(0, 0, W, H, fill=BG_CARD, outline="")
        c.create_text(W//2, 8, text="LSB vs DCT Comparison",
                      fill=TEXT_MED, font=FONT_MONO)

        chart_w = W - pad_l - pad_r
        chart_h = H - pad_t - pad_b
        n = len(bars)
        group_w = chart_w // n

        for i, (label, lsb_val, dct_val, scale) in enumerate(bars):
            if not isinstance(lsb_val, (int, float)): lsb_val = 0
            if not isinstance(dct_val, (int, float)): dct_val = 0
            x0 = pad_l + i * group_w
            bw = group_w // 3

            # LSB bar
            lh = int(chart_h * min(lsb_val, scale) / scale)
            lx = x0 + bw // 4
            c.create_rectangle(lx, pad_t + chart_h - lh, lx + bw,
                                pad_t + chart_h, fill=ACCENT, outline="")
            c.create_text(lx + bw//2, pad_t + chart_h - lh - 8,
                          text=f"{lsb_val:.1f}", fill=ACCENT, font=FONT_MONO)

            # DCT bar
            dh = int(chart_h * min(dct_val, scale) / scale)
            dx = lx + bw + 4
            c.create_rectangle(dx, pad_t + chart_h - dh, dx + bw,
                                pad_t + chart_h, fill=ACCENT2, outline="")
            c.create_text(dx + bw//2, pad_t + chart_h - dh - 8,
                          text=f"{dct_val:.1f}", fill=ACCENT2, font=FONT_MONO)

            # Label
            c.create_text(x0 + group_w//2, H - 12,
                          text=label, fill=TEXT_MED, font=FONT_MONO)

        # Legend
        c.create_rectangle(W-120, 10, W-110, 20, fill=ACCENT,  outline="")
        c.create_text(W-104, 15, text="LSB", fill=ACCENT,  font=FONT_MONO, anchor="w")
        c.create_rectangle(W-80,  10, W-70,  20, fill=ACCENT2, outline="")
        c.create_text(W-64,  15, text="DCT", fill=ACCENT2, font=FONT_MONO, anchor="w")

        # Baseline
        c.create_line(pad_l, pad_t + chart_h, W - pad_r, pad_t + chart_h,
                      fill=BORDER, width=1)


# ── Helpers ───────────────────────────────────────────────────────────────────

def _prob_color(p: float) -> str:
    if p < 0.25:  return GREEN_OK
    if p < 0.50:  return ACCENT
    if p < 0.75:  return YELLOW
    return ACCENT3


# ══════════════════════════════════════════════════════════════════════════════
# Seed alignment fix
# The embed functions were called with derive_seed(password, blob_salt),
# but at extraction time we don't have the blob_salt. We patch embed calls
# to use the same fixed-salt scheme as extraction.
# ══════════════════════════════════════════════════════════════════════════════

import hashlib as _hl, struct as _struct

def _fixed_seed(password: str) -> int:
    raw = _hl.pbkdf2_hmac(
        "sha256",
        (password + ":steg_seed").encode(),
        b"steg_fixed_layout_salt_v1",
        iterations=10_000,
        dklen=8,
    )
    return _struct.unpack(">Q", raw)[0]


# Monkey-patch run functions to use fixed seed
_orig_embed = StegoApp._run_embed_thread
_orig_extract = StegoApp._run_extract_thread

def _new_embed(self, message, password, mode):
    def task():
        try:
            log = self._embed_log
            self._log(log, f"[→] Starting {mode} embedding pipeline…")
            self._log(log, f"[→] Message length: {len(message)} chars")
            self._set_status("Encrypting message…")

            blob = encryption.encrypt_message(message, password)
            self._last_payload = blob
            self._log(log, f"[✔] AES-256 encrypted: {len(blob)} bytes")

            seed = _fixed_seed(password)
            self._log(log, f"[✔] Steg seed derived: {seed & 0xFFFF:04X}…")
            self._set_status("Embedding hidden data…")

            cover = self._cover_image.copy()
            if mode == "LSB":
                stego = stego_lsb.embed_lsb(cover, blob, seed)
            else:
                stego = stego_dct.embed_dct(cover, blob, seed)

            self._stego_image = stego
            self._log(log, f"[✔] Embedding complete ({mode} mode)")
            self._log(log, f"    Payload: {len(blob)} bytes embedded")
            self.after(0, self._show_stego)
            self.after(0, lambda: self._set_status(
                f"✔ Embedding successful | {mode} | {len(blob)} bytes hidden"))
            self._log(log, "[✔] Stego image ready. Save it as PNG (lossless).")
        except Exception as e:
            self.after(0, lambda: self._log(self._embed_log, f"[✘] ERROR: {e}"))
            self.after(0, lambda: self._set_status(f"✘ Embedding failed"))
            self.after(0, lambda: messagebox.showerror("Embed Error", str(e)))
    threading.Thread(target=task, daemon=True).start()

def _new_extract(self, password, mode):
    def task():
        try:
            log = self._extract_log
            self._log(log, f"[→] Starting {mode} extraction pipeline…")
            self._set_status("Extracting hidden data…")
            seed = _fixed_seed(password)
            self._log(log, f"[✔] Steg seed derived: {seed & 0xFFFF:04X}…")
            stego = self._stego_image.copy()
            if mode == "LSB":
                blob = stego_lsb.extract_lsb(stego, seed)
            else:
                blob = stego_dct.extract_dct(stego, seed)
            self._log(log, f"[✔] Raw blob extracted: {len(blob)} bytes")
            self._set_status("Decrypting…")
            plaintext = encryption.decrypt_message(blob, password)
            self._log(log, f"[✔] Decryption successful!")
            self._log(log, f"    Recovered: {len(plaintext)} chars")
            self.after(0, lambda: self._recovered_box.set_content(plaintext))
            self.after(0, lambda: self._set_status(
                f"✔ Extraction successful | {len(plaintext)} chars recovered"))
        except Exception as e:
            self.after(0, lambda: self._log(self._extract_log, f"[✘] ERROR: {e}"))
            self.after(0, lambda: self._set_status(f"✘ Extraction failed"))
            self.after(0, lambda: messagebox.showerror("Extract Error", str(e)))
    threading.Thread(target=task, daemon=True).start()

StegoApp._run_embed_thread   = _new_embed
StegoApp._run_extract_thread = _new_extract


# ══════════════════════════════════════════════════════════════════════════════
# Entry point
# ══════════════════════════════════════════════════════════════════════════════

if __name__ == "__main__":
    app = StegoApp()
    app.mainloop()
