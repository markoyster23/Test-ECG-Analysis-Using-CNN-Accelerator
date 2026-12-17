"""
gui_app.py
----------
Modern Desktop GUI for ECG-ResViT Analysis and Real-Time Simulation.
Built with CustomTkinter and Matplotlib for high-performance medical AI visualization.

Run:
    python gui_app.py
"""

import os
import sys
import json
import time
import queue
import threading
import traceback
import numpy as np
import scipy.io as sio
from scipy.signal import find_peaks

import tkinter as tk
from tkinter import filedialog, messagebox
import customtkinter as ctk
from PIL import Image

import matplotlib
matplotlib.use("TkAgg")
from matplotlib.figure import Figure
from matplotlib.backends.backend_tkagg import FigureCanvasTkAgg, NavigationToolbar2Tk
import matplotlib.pyplot as plt

# Ensure project root is in path
PROJECT_ROOT = os.path.dirname(os.path.abspath(__file__))
if PROJECT_ROOT not in sys.path:
    sys.path.insert(0, PROJECT_ROOT)

from preprocessing import download_ecg_data, load_raw_ecg, CLASS_NAMES, get_dataset
from model import build_cnn_vit_model

# Appearance settings
ctk.set_appearance_mode("Dark")
ctk.set_default_color_theme("blue")

DATA_DIR = os.path.join(PROJECT_ROOT, "data")
RESULTS_DIR = os.path.join(PROJECT_ROOT, "results")
MODEL_PATH = os.path.join(RESULTS_DIR, "best_cnn_vit_model.keras")
SUMMARY_PATH = os.path.join(RESULTS_DIR, "training_summary.json")

SAMPLING_RATE = 128.0  # Hz
SEGMENT_LEN = 4096     # 32 seconds at 128 Hz


class ECGDesktopApp(ctk.CTk):
    def __init__(self):
        super().__init__()

        self.title("ECG-ResViT Diagnostic & Simulation Workstation")
        self.geometry("1300x860")
        self.minsize(1100, 750)

        # Application state
        self.raw_signals = None
        self.raw_labels = None
        self.current_record_idx = 0
        self.current_signal = None  # Full recording (65536,)
        self.current_window = None  # Current 4096-sample window
        self.current_offset = 0

        # Model & Inference state
        self.loaded_model = None
        self.model_loaded = False

        # Simulation / Streaming state
        self.is_streaming = False
        self.stream_speed = 1.0
        self.stream_cursor = 0
        self.stream_thread = None

        # Training state
        self.is_training = False
        self.cancel_training = False
        self.train_thread = None
        self.train_queue = queue.Queue()

        # Evaluation & Results state
        self.saved_results_data = None
        self._results_images_cache = []

        self._build_ui()
        self._load_initial_data_background()
        self._check_queue()

    def _build_ui(self):
        # Top Header Frame
        header = ctk.CTkFrame(self, height=65, corner_radius=0, fg_color="#131722")
        header.pack(fill="x", side="top")

        title_box = ctk.CTkFrame(header, fg_color="transparent")
        title_box.pack(side="left", padx=20, pady=10)

        title_lbl = ctk.CTkLabel(
            title_box,
            text="🫀 ECG-ResViT Diagnostic Station",
            font=ctk.CTkFont(size=20, weight="bold"),
            text_color="#00e5ff"
        )
        title_lbl.pack(anchor="w")

        sub_lbl = ctk.CTkLabel(
            title_box,
            text="Hybrid Residual CNN + Vision Transformer · PhysioNet MIT-BIH & BIDMC",
            font=ctk.CTkFont(size=12),
            text_color="#90caf9"
        )
        sub_lbl.pack(anchor="w")

        # Badges on Header Right
        badges_frame = ctk.CTkFrame(header, fg_color="transparent")
        badges_frame.pack(side="right", padx=20, pady=10)

        self.lbl_status_dataset = ctk.CTkLabel(
            badges_frame, text="● Dataset: Checking...", font=ctk.CTkFont(size=12, weight="bold"), text_color="#ffa726"
        )
        self.lbl_status_dataset.pack(side="left", padx=10)

        self.lbl_status_model = ctk.CTkLabel(
            badges_frame, text="● Model: Checking...", font=ctk.CTkFont(size=12, weight="bold"), text_color="#ffa726"
        )
        self.lbl_status_model.pack(side="left", padx=10)

        # Main Tabview
        self.tabview = ctk.CTkTabview(self, corner_radius=10)
        self.tabview.pack(fill="both", expand=True, padx=15, pady=10)

        self.tab_diag = self.tabview.add(" 🫀 Live Diagnosis & Simulation ")
        self.tab_data = self.tabview.add(" 📂 Dataset Browser ")
        self.tab_train = self.tabview.add(" 🚀 Model Training ")
        self.tab_results = self.tabview.add(" 📊 Evaluation & Results ")

        self._build_tab_diag()
        self._build_tab_data()
        self._build_tab_train()
        self._build_tab_results()

    # =========================================================================
    # TAB 1: Live Diagnosis & ECG Simulation
    # =========================================================================
    def _build_tab_diag(self):
        pane = self.tab_diag

        # Left Control & Metrics Panel
        left_frame = ctk.CTkFrame(pane, width=380, corner_radius=10, fg_color="#181d29")
        left_frame.pack(side="left", fill="y", padx=(10, 5), pady=10)
        left_frame.pack_propagate(False)

        # Source Selection Card
        src_box = ctk.CTkFrame(left_frame, fg_color="#202738", corner_radius=8)
        src_box.pack(fill="x", padx=10, pady=10)

        ctk.CTkLabel(src_box, text="ECG Signal Source", font=ctk.CTkFont(size=14, weight="bold"), text_color="#00e5ff").pack(anchor="w", padx=10, pady=(10, 5))

        self.src_var = ctk.StringVar(value="PhysioNet Record")
        src_opt = ctk.CTkOptionMenu(
            src_box,
            values=["PhysioNet Record", "Synthetic Rhythm Simulator", "Load File (.mat/.csv/.json)"],
            variable=self.src_var,
            command=self._on_source_change
        )
        src_opt.pack(fill="x", padx=10, pady=5)

        # Record Selector
        self.record_select_frame = ctk.CTkFrame(src_box, fg_color="transparent")
        self.record_select_frame.pack(fill="x", padx=10, pady=5)

        rec_header = ctk.CTkFrame(self.record_select_frame, fg_color="transparent")
        rec_header.pack(fill="x")
        ctk.CTkLabel(rec_header, text="Patient Record Index:", font=ctk.CTkFont(size=12)).pack(side="left")
        self.lbl_record_info = ctk.CTkLabel(rec_header, text="#0 (ARR)", font=ctk.CTkFont(size=12, weight="bold"), text_color="#ff5252")
        self.lbl_record_info.pack(side="right")

        self.slider_record = ctk.CTkSlider(
            self.record_select_frame, from_=0, to=161, number_of_steps=161, command=self._on_record_slider
        )
        self.slider_record.set(0)
        self.slider_record.pack(fill="x", pady=(2, 8))

        # Window Offset Slider
        offset_header = ctk.CTkFrame(self.record_select_frame, fg_color="transparent")
        offset_header.pack(fill="x")
        ctk.CTkLabel(offset_header, text="Window Position (0 - 512s):", font=ctk.CTkFont(size=12)).pack(side="left")
        self.lbl_offset_val = ctk.CTkLabel(offset_header, text="0.0s (0 / 16)", font=ctk.CTkFont(size=12, weight="bold"))
        self.lbl_offset_val.pack(side="right")

        self.slider_offset = ctk.CTkSlider(
            self.record_select_frame, from_=0, to=15, number_of_steps=15, command=self._on_offset_slider
        )
        self.slider_offset.set(0)
        self.slider_offset.pack(fill="x", pady=(2, 8))

        # Simulation & Streaming Controls
        stream_box = ctk.CTkFrame(left_frame, fg_color="#202738", corner_radius=8)
        stream_box.pack(fill="x", padx=10, pady=5)

        ctk.CTkLabel(stream_box, text="Live Monitor & Playback", font=ctk.CTkFont(size=14, weight="bold"), text_color="#00e5ff").pack(anchor="w", padx=10, pady=(10, 5))

        btn_row = ctk.CTkFrame(stream_box, fg_color="transparent")
        btn_row.pack(fill="x", padx=10, pady=5)

        self.btn_stream = ctk.CTkButton(
            btn_row, text="▶ Stream ECG", fg_color="#00c853", hover_color="#00a844", command=self._toggle_stream, width=150
        )
        self.btn_stream.pack(side="left", expand=True, padx=2)

        self.btn_classify = ctk.CTkButton(
            btn_row, text="⚡ Run AI Diagnosis", fg_color="#2979ff", hover_color="#1565c0", command=self._run_inference_current_window, width=150
        )
        self.btn_classify.pack(side="right", expand=True, padx=2)

        speed_row = ctk.CTkFrame(stream_box, fg_color="transparent")
        speed_row.pack(fill="x", padx=10, pady=(2, 10))
        ctk.CTkLabel(speed_row, text="Playback Speed:", font=ctk.CTkFont(size=12)).pack(side="left")
        self.speed_opt = ctk.CTkSegmentedButton(speed_row, values=["1x", "2x", "4x"], command=self._on_speed_change)
        self.speed_opt.set("1x")
        self.speed_opt.pack(side="right")

        # Diagnosis Result Card
        diag_card = ctk.CTkFrame(left_frame, fg_color="#202738", corner_radius=8)
        diag_card.pack(fill="both", expand=True, padx=10, pady=10)

        ctk.CTkLabel(diag_card, text="AI Classification Outcome", font=ctk.CTkFont(size=14, weight="bold"), text_color="#00e5ff").pack(anchor="w", padx=10, pady=(10, 5))

        self.badge_prediction = ctk.CTkLabel(
            diag_card,
            text="READY FOR ANALYSIS",
            font=ctk.CTkFont(size=18, weight="bold"),
            fg_color="#37474f",
            text_color="#ffffff",
            corner_radius=8,
            height=40
        )
        self.badge_prediction.pack(fill="x", padx=15, pady=8)

        # Heart Rate & Metrics
        hr_row = ctk.CTkFrame(diag_card, fg_color="transparent")
        hr_row.pack(fill="x", padx=15, pady=5)

        self.lbl_hr = ctk.CTkLabel(hr_row, text="Heart Rate: — BPM", font=ctk.CTkFont(size=13, weight="bold"), text_color="#69f0ae")
        self.lbl_hr.pack(side="left")

        self.lbl_rr = ctk.CTkLabel(hr_row, text="Avg RR: — ms", font=ctk.CTkFont(size=13), text_color="#b0bec5")
        self.lbl_rr.pack(side="right")

        # Probability Bars
        prob_box = ctk.CTkFrame(diag_card, fg_color="#181d29", corner_radius=6)
        prob_box.pack(fill="x", padx=15, pady=10)

        # ARR Bar
        arr_row = ctk.CTkFrame(prob_box, fg_color="transparent")
        arr_row.pack(fill="x", padx=8, pady=4)
        ctk.CTkLabel(arr_row, text="ARR (Arrhythmia):", font=ctk.CTkFont(size=11, weight="bold"), text_color="#ff5252", width=120, anchor="w").pack(side="left")
        self.bar_arr = ctk.CTkProgressBar(arr_row, height=12, progress_color="#ff5252")
        self.bar_arr.set(0)
        self.bar_arr.pack(side="left", fill="x", expand=True, padx=5)
        self.lbl_prob_arr = ctk.CTkLabel(arr_row, text="0.0%", font=ctk.CTkFont(size=11), width=45)
        self.lbl_prob_arr.pack(side="right")

        # CHF Bar
        chf_row = ctk.CTkFrame(prob_box, fg_color="transparent")
        chf_row.pack(fill="x", padx=8, pady=4)
        ctk.CTkLabel(chf_row, text="CHF (Congestive Heart):", font=ctk.CTkFont(size=11, weight="bold"), text_color="#ffab00", width=120, anchor="w").pack(side="left")
        self.bar_chf = ctk.CTkProgressBar(chf_row, height=12, progress_color="#ffab00")
        self.bar_chf.set(0)
        self.bar_chf.pack(side="left", fill="x", expand=True, padx=5)
        self.lbl_prob_chf = ctk.CTkLabel(chf_row, text="0.0%", font=ctk.CTkFont(size=11), width=45)
        self.lbl_prob_chf.pack(side="right")

        # NSR Bar
        nsr_row = ctk.CTkFrame(prob_box, fg_color="transparent")
        nsr_row.pack(fill="x", padx=8, pady=4)
        ctk.CTkLabel(nsr_row, text="NSR (Normal Sinus):", font=ctk.CTkFont(size=11, weight="bold"), text_color="#00e676", width=120, anchor="w").pack(side="left")
        self.bar_nsr = ctk.CTkProgressBar(nsr_row, height=12, progress_color="#00e676")
        self.bar_nsr.set(0)
        self.bar_nsr.pack(side="left", fill="x", expand=True, padx=5)
        self.lbl_prob_nsr = ctk.CTkLabel(nsr_row, text="0.0%", font=ctk.CTkFont(size=11), width=45)
        self.lbl_prob_nsr.pack(side="right")

        # Right Waveform Plot Area
        right_frame = ctk.CTkFrame(pane, corner_radius=10, fg_color="#181d29")
        right_frame.pack(side="right", fill="both", expand=True, padx=(5, 10), pady=10)

        # Plot Controls Header
        plot_header = ctk.CTkFrame(right_frame, fg_color="transparent")
        plot_header.pack(fill="x", padx=15, pady=8)

        ctk.CTkLabel(plot_header, text="Real-Time Lead-II ECG Waveform", font=ctk.CTkFont(size=15, weight="bold"), text_color="#00e5ff").pack(side="left")

        self.view_mode_seg = ctk.CTkSegmentedButton(
            plot_header, values=["Full Window (32s)", "Zoomed Beats (5s)", "Power Spectrum (FFT)"], command=self._on_plot_mode_change
        )
        self.view_mode_seg.set("Full Window (32s)")
        self.view_mode_seg.pack(side="right")

        # Matplotlib Canvas for ECG
        self.fig_ecg = Figure(figsize=(8, 5.5), dpi=100, facecolor="#131722")
        self.ax_ecg = self.fig_ecg.add_subplot(111)
        self._format_ecg_axes(self.ax_ecg)

        self.canvas_ecg = FigureCanvasTkAgg(self.fig_ecg, master=right_frame)
        self.canvas_ecg.get_tk_widget().pack(fill="both", expand=True, padx=10, pady=(0, 10))

    def _format_ecg_axes(self, ax):
        ax.set_facecolor("#0a0e17")
        ax.grid(True, which="both", color="#1c2d3d", linestyle="--", linewidth=0.7)
        ax.tick_params(colors="#90caf9", labelsize=9)
        for spine in ax.spines.values():
            spine.set_color("#263238")
        ax.set_xlabel("Time (seconds)", color="#90caf9", fontsize=10)
        ax.set_ylabel("Amplitude (normalized / mV)", color="#90caf9", fontsize=10)

    # =========================================================================
    # TAB 2: Dataset Explorer
    # =========================================================================
    def _build_tab_data(self):
        pane = self.tab_data

        left_side = ctk.CTkFrame(pane, width=320, corner_radius=10, fg_color="#181d29")
        left_side.pack(side="left", fill="y", padx=10, pady=10)
        left_side.pack_propagate(False)

        ctk.CTkLabel(left_side, text="PhysioNet ECG Dataset", font=ctk.CTkFont(size=16, weight="bold"), text_color="#00e5ff").pack(anchor="w", padx=15, pady=(15, 5))

        info_text = (
            "Source: MathWorks PhysioNet ECG Repository\n"
            "• Total Recordings: 162 patient records\n"
            "• Sampling Rate: 128 Hz (512 sec / rec)\n"
            "• Samples per Record: 65,536 points\n"
            "• Class ARR: 96 records (Arrhythmia)\n"
            "• Class CHF: 30 records (Heart Failure)\n"
            "• Class NSR: 36 records (Normal Sinus)\n"
        )
        ctk.CTkLabel(left_side, text=info_text, justify="left", font=ctk.CTkFont(size=12), text_color="#cfd8dc").pack(anchor="w", padx=15, pady=5)

        # Class Filter buttons
        ctk.CTkLabel(left_side, text="Filter Class:", font=ctk.CTkFont(size=13, weight="bold")).pack(anchor="w", padx=15, pady=(15, 5))
        self.class_filter_seg = ctk.CTkSegmentedButton(left_side, values=["All (162)", "ARR (96)", "CHF (30)", "NSR (36)"], command=self._on_filter_records)
        self.class_filter_seg.set("All (162)")
        self.class_filter_seg.pack(fill="x", padx=15, pady=5)

        # Record Listbox
        ctk.CTkLabel(left_side, text="Record List:", font=ctk.CTkFont(size=13, weight="bold")).pack(anchor="w", padx=15, pady=(10, 5))
        self.record_scroll = ctk.CTkScrollableFrame(left_side, height=350, fg_color="#131722")
        self.record_scroll.pack(fill="both", expand=True, padx=15, pady=(0, 15))

        # Right Preview Area
        right_side = ctk.CTkFrame(pane, corner_radius=10, fg_color="#181d29")
        right_side.pack(side="right", fill="both", expand=True, padx=10, pady=10)

        ctk.CTkLabel(right_side, text="Full 512-Second Signal & Class Distribution", font=ctk.CTkFont(size=15, weight="bold"), text_color="#00e5ff").pack(anchor="w", padx=15, pady=10)

        self.fig_data = Figure(figsize=(8, 6), dpi=100, facecolor="#131722")
        self.ax_data_full = self.fig_data.add_subplot(211)
        self.ax_data_stats = self.fig_data.add_subplot(212)
        self._format_ecg_axes(self.ax_data_full)
        self._format_ecg_axes(self.ax_data_stats)
        self.fig_data.tight_layout()

        self.canvas_data = FigureCanvasTkAgg(self.fig_data, master=right_side)
        self.canvas_data.get_tk_widget().pack(fill="both", expand=True, padx=10, pady=10)

    # =========================================================================
    # TAB 3: Model Training
    # =========================================================================
    def _build_tab_train(self):
        pane = self.tab_train

        left_cfg = ctk.CTkFrame(pane, width=360, corner_radius=10, fg_color="#181d29")
        left_cfg.pack(side="left", fill="y", padx=10, pady=10)
        left_cfg.pack_propagate(False)

        ctk.CTkLabel(left_cfg, text="Training Configuration", font=ctk.CTkFont(size=16, weight="bold"), text_color="#00e5ff").pack(anchor="w", padx=15, pady=(15, 5))

        # Mode Selection
        ctk.CTkLabel(left_cfg, text="Execution Mode:", font=ctk.CTkFont(size=12)).pack(anchor="w", padx=15, pady=(8, 2))
        self.train_mode_seg = ctk.CTkSegmentedButton(left_cfg, values=["Quick Test", "Full 5-Fold CV", "Custom"], command=self._on_train_mode_change)
        self.train_mode_seg.set("Quick Test")
        self.train_mode_seg.pack(fill="x", padx=15, pady=4)

        # Sliders
        # Epochs
        e_row = ctk.CTkFrame(left_cfg, fg_color="transparent")
        e_row.pack(fill="x", padx=15, pady=(8, 2))
        ctk.CTkLabel(e_row, text="Epochs:").pack(side="left")
        self.lbl_train_epochs = ctk.CTkLabel(e_row, text="2", font=ctk.CTkFont(weight="bold"))
        self.lbl_train_epochs.pack(side="right")
        self.slider_train_epochs = ctk.CTkSlider(left_cfg, from_=1, to=100, number_of_steps=99, command=lambda v: self.lbl_train_epochs.configure(text=str(int(v))))
        self.slider_train_epochs.set(2)
        self.slider_train_epochs.pack(fill="x", padx=15)

        # Batch Size
        b_row = ctk.CTkFrame(left_cfg, fg_color="transparent")
        b_row.pack(fill="x", padx=15, pady=(8, 2))
        ctk.CTkLabel(b_row, text="Batch Size:").pack(side="left")
        self.lbl_train_batch = ctk.CTkLabel(b_row, text="16", font=ctk.CTkFont(weight="bold"))
        self.lbl_train_batch.pack(side="right")
        self.slider_train_batch = ctk.CTkSlider(left_cfg, from_=4, to=64, number_of_steps=15, command=lambda v: self.lbl_train_batch.configure(text=str(int(v))))
        self.slider_train_batch.set(16)
        self.slider_train_batch.pack(fill="x", padx=15)

        # Samples per class
        s_row = ctk.CTkFrame(left_cfg, fg_color="transparent")
        s_row.pack(fill="x", padx=15, pady=(8, 2))
        ctk.CTkLabel(s_row, text="Samples / Class:").pack(side="left")
        self.lbl_train_samples = ctk.CTkLabel(s_row, text="60", font=ctk.CTkFont(weight="bold"))
        self.lbl_train_samples.pack(side="right")
        self.slider_train_samples = ctk.CTkSlider(left_cfg, from_=20, to=500, number_of_steps=48, command=lambda v: self.lbl_train_samples.configure(text=str(int(v))))
        self.slider_train_samples.set(60)
        self.slider_train_samples.pack(fill="x", padx=15)

        # Buttons
        self.btn_start_train = ctk.CTkButton(
            left_cfg, text="🚀 Start Training Pipeline", fg_color="#00c853", hover_color="#00a844", command=self._start_training
        )
        self.btn_start_train.pack(fill="x", padx=15, pady=(20, 8))

        self.btn_cancel_train = ctk.CTkButton(
            left_cfg, text="⛔ Cancel Training", fg_color="#d50000", hover_color="#b71c1c", state="disabled", command=self._cancel_training
        )
        self.btn_cancel_train.pack(fill="x", padx=15, pady=4)

        # Progress bar
        self.train_prog_bar = ctk.CTkProgressBar(left_cfg, height=14, progress_color="#00e5ff")
        self.train_prog_bar.set(0)
        self.train_prog_bar.pack(fill="x", padx=15, pady=(15, 4))
        self.lbl_train_status = ctk.CTkLabel(left_cfg, text="Status: Idle", font=ctk.CTkFont(size=11), text_color="#90caf9")
        self.lbl_train_status.pack(anchor="w", padx=15)

        # Right Live Curves & Logs
        right_train = ctk.CTkFrame(pane, corner_radius=10, fg_color="#181d29")
        right_train.pack(side="right", fill="both", expand=True, padx=10, pady=10)

        # Live Chart
        self.fig_train = Figure(figsize=(8, 4), dpi=100, facecolor="#131722")
        self.ax_train_loss = self.fig_train.add_subplot(121)
        self.ax_train_acc = self.fig_train.add_subplot(122)
        self._format_ecg_axes(self.ax_train_loss)
        self._format_ecg_axes(self.ax_train_acc)
        self.ax_train_loss.set_title("Training & Validation Loss", color="#00e5ff", fontsize=11)
        self.ax_train_acc.set_title("Training & Validation Accuracy", color="#00e5ff", fontsize=11)
        self.fig_train.tight_layout()

        self.canvas_train = FigureCanvasTkAgg(self.fig_train, master=right_train)
        self.canvas_train.get_tk_widget().pack(fill="both", expand=True, padx=10, pady=10)

        # Console Text Box
        self.txt_train_log = ctk.CTkTextbox(right_train, height=150, font=ctk.CTkFont(family="Consolas", size=11), fg_color="#0a0e17")
        self.txt_train_log.pack(fill="x", padx=10, pady=(0, 10))

    # =========================================================================
    # TAB 4: Evaluation & Results
    # =========================================================================
    def _build_tab_results(self):
        pane = self.tab_results

        top_metrics = ctk.CTkFrame(pane, height=90, corner_radius=10, fg_color="#181d29")
        top_metrics.pack(fill="x", padx=10, pady=10)

        # Metrics cards
        self.metric_cards = {}
        self.metric_title_labels = {}
        keys = [
            ("Accuracy", "acc", "#00e5ff"),
            ("Loss", "loss", "#ff5252"),
            ("Precision", "prec", "#ffab00"),
            ("Recall / Sens.", "rec", "#69f0ae"),
            ("F1 Score", "f1", "#b388ff"),
            ("ROC AUC", "auc", "#40c4ff"),
            ("Specificity", "spec", "#ffd740"),
        ]
        for title, key, color in keys:
            card = ctk.CTkFrame(top_metrics, fg_color="#202738", corner_radius=8)
            card.pack(side="left", fill="both", expand=True, padx=5, pady=8)
            t_lbl = ctk.CTkLabel(card, text=title, font=ctk.CTkFont(size=11), text_color="#90caf9")
            t_lbl.pack(pady=(5, 0))
            self.metric_title_labels[key] = t_lbl
            lbl = ctk.CTkLabel(card, text="—", font=ctk.CTkFont(size=16, weight="bold"), text_color=color)
            lbl.pack(pady=(0, 5))
            self.metric_cards[key] = lbl

        # Results Plots View (Confusion Matrix & ROC)
        main_plots = ctk.CTkFrame(pane, corner_radius=10, fg_color="#181d29")
        main_plots.pack(fill="both", expand=True, padx=10, pady=(0, 10))

        plot_ctrls = ctk.CTkFrame(main_plots, fg_color="transparent")
        plot_ctrls.pack(fill="x", padx=15, pady=8)

        ctk.CTkLabel(plot_ctrls, text="Visualized Fold:", font=ctk.CTkFont(size=13, weight="bold")).pack(side="left", padx=(0, 8))
        self.results_fold_seg = ctk.CTkSegmentedButton(
            plot_ctrls,
            values=["All 5 Folds", "Fold 1", "Fold 2", "Fold 3", "Fold 4", "Fold 5", "Final Model"],
            command=self._on_results_fold_change
        )
        self.results_fold_seg.set("All 5 Folds")
        self.results_fold_seg.pack(side="left", padx=(0, 15))

        ctk.CTkLabel(plot_ctrls, text="Graph Type:", font=ctk.CTkFont(size=12, weight="bold")).pack(side="left", padx=(0, 6))
        self.results_type_seg = ctk.CTkSegmentedButton(
            plot_ctrls,
            values=["Both (CM & ROC)", "Confusion Matrix", "ROC Curve"],
            command=lambda _: self._on_results_fold_change(self.results_fold_seg.get())
        )
        self.results_type_seg.set("Both (CM & ROC)")
        self.results_type_seg.pack(side="left")

        self.btn_refresh_results = ctk.CTkButton(
            plot_ctrls, text="🔄 Reload Summary", width=140, command=self._load_saved_results
        )
        self.btn_refresh_results.pack(side="right")

        self.results_scroll = ctk.CTkScrollableFrame(main_plots, fg_color="#131722", corner_radius=8)
        self.results_scroll.pack(fill="both", expand=True, padx=10, pady=10)

    # =========================================================================
    # Data & Model Background Loading
    # =========================================================================
    def _load_initial_data_background(self):
        def worker():
            # Check dataset
            try:
                mat_path = download_ecg_data(DATA_DIR)
                signals, labels = load_raw_ecg(mat_path)
                self.raw_signals = signals
                self.raw_labels = labels
                self.after(0, self._on_dataset_loaded_ui)
            except Exception as e:
                self.after(0, lambda: self.lbl_status_dataset.configure(text="● Dataset: Missing", text_color="#ff5252"))

            # Check / Load model
            if os.path.exists(MODEL_PATH):
                try:
                    import tensorflow as tf
                    self.loaded_model = tf.keras.models.load_model(MODEL_PATH)
                    self.model_loaded = True
                    self.after(0, lambda: self.lbl_status_model.configure(text="● Model: Ready ✓", text_color="#00e676"))
                except Exception as e:
                    self.after(0, lambda: self.lbl_status_model.configure(text="● Model: Load Error", text_color="#ff5252"))
            else:
                self.after(0, lambda: self.lbl_status_model.configure(text="● Model: Not Trained", text_color="#ffa726"))

            # Check saved results
            self.after(0, self._load_saved_results)

        threading.Thread(target=worker, daemon=True).start()

    def _on_dataset_loaded_ui(self):
        self.lbl_status_dataset.configure(text="● Dataset: Ready (162) ✓", text_color="#00e676")
        self._populate_dataset_browser()
        self._select_record(0)

    def _populate_dataset_browser(self):
        # Clear existing
        for widget in self.record_scroll.winfo_children():
            widget.destroy()

        if self.raw_signals is None:
            return

        for idx, label in enumerate(self.raw_labels):
            color = "#ff5252" if label == "ARR" else ("#ffab00" if label == "CHF" else "#00e676")
            btn = ctk.CTkButton(
                self.record_scroll,
                text=f"Record #{idx:03d} — {label}",
                fg_color="#202738",
                hover_color="#2c384e",
                text_color=color,
                anchor="w",
                command=lambda i=idx: self._on_select_record_from_list(i)
            )
            btn.pack(fill="x", pady=2)

        self._plot_dataset_distribution()

    def _plot_dataset_distribution(self):
        if self.raw_labels is None:
            return
        self.ax_data_stats.clear()
        self._format_ecg_axes(self.ax_data_stats)

        counts = [int((self.raw_labels == c).sum()) for c in CLASS_NAMES]
        colors = ["#ff5252", "#ffab00", "#00e676"]
        bars = self.ax_data_stats.bar(CLASS_NAMES, counts, color=colors, width=0.5, edgecolor="#ffffff", linewidth=0.5)
        for bar, count in zip(bars, counts):
            self.ax_data_stats.text(bar.get_x() + bar.get_width() / 2, bar.get_height() + 1, str(count), ha="center", va="bottom", color="#ffffff", fontweight="bold")
        self.ax_data_stats.set_title("PhysioNet ECG Class Distribution", color="#00e5ff", fontsize=11)
        self.ax_data_stats.set_ylabel("Patient Recordings", color="#90caf9")
        self.canvas_data.draw_idle()

    # =========================================================================
    # Interaction Handlers: Diagnosis & Waveform
    # =========================================================================
    def _on_source_change(self, choice):
        if choice == "PhysioNet Record":
            self.record_select_frame.pack(fill="x", padx=10, pady=5)
            self._select_record(self.current_record_idx)
        elif choice == "Synthetic Rhythm Simulator":
            self.record_select_frame.pack_forget()
            self._generate_synthetic_rhythm()
        elif choice == "Load File (.mat/.csv/.json)":
            self.record_select_frame.pack_forget()
            self._open_file_dialog()

    def _generate_synthetic_rhythm(self):
        # 32 seconds at 128 Hz = 4096 samples
        t = np.linspace(0, 32, SEGMENT_LEN)
        # Synthetic ECG shape with P-Q-R-S-T complexes
        hr_hz = 1.2  # 72 BPM
        ecg_synth = np.sin(2 * np.pi * hr_hz * t) * 0.1
        # Add sharp R-peaks
        for beat_time in np.arange(0.2, 32, 1.0 / hr_hz):
            idx = int(beat_time * SAMPLING_RATE)
            if idx < SEGMENT_LEN - 10:
                ecg_synth[idx - 2:idx + 3] += np.array([0.4, 0.9, 1.5, 0.7, -0.3])
        # Add subtle noise
        ecg_synth += np.random.normal(0, 0.05, SEGMENT_LEN)
        self.current_window = ecg_synth.astype(np.float32)
        self._update_ecg_plot()

    def _open_file_dialog(self):
        path = filedialog.askopenfilename(
            title="Select ECG Recording",
            filetypes=[("ECG Files", "*.mat *.csv *.json"), ("MAT Files", "*.mat"), ("CSV Files", "*.csv"), ("JSON Files", "*.json")]
        )
        if not path:
            return
        try:
            if path.endswith(".mat"):
                m = sio.loadmat(path, struct_as_record=False, squeeze_me=True)
                for k in ["signal", "data", "ecg", "ECGData"]:
                    if k in m:
                        raw = m[k]
                        if hasattr(raw, "Data"):
                            raw = raw.Data
                        self.current_signal = np.asarray(raw, dtype=np.float32).flatten()
                        break
            elif path.endswith(".csv"):
                self.current_signal = np.loadtxt(path, delimiter=",").flatten().astype(np.float32)
            elif path.endswith(".json"):
                with open(path) as f:
                    data = json.load(f)
                    arr = data if isinstance(data, list) else data.get("signal", [])
                    self.current_signal = np.array(arr, dtype=np.float32)

            if self.current_signal is not None and len(self.current_signal) > 0:
                self.current_offset = 0
                self.current_window = self.current_signal[:SEGMENT_LEN]
                self._update_ecg_plot()
                messagebox.showinfo("Loaded", f"Loaded ECG signal with {len(self.current_signal)} samples.")
        except Exception as e:
            messagebox.showerror("Load Error", str(e))

    def _on_record_slider(self, val):
        idx = int(val)
        self._select_record(idx)

    def _on_select_record_from_list(self, idx):
        self.slider_record.set(idx)
        self._select_record(idx)
        self.tabview.set(" 🫀 Live Diagnosis & Simulation ")

    def _select_record(self, idx):
        if self.raw_signals is None or idx >= len(self.raw_signals):
            return
        self.current_record_idx = idx
        label = self.raw_labels[idx]
        color = "#ff5252" if label == "ARR" else ("#ffab00" if label == "CHF" else "#00e676")
        self.lbl_record_info.configure(text=f"#{idx:03d} ({label})", text_color=color)

        self.current_signal = self.raw_signals[idx]
        self._on_offset_slider(self.slider_offset.get())
        self._plot_full_dataset_preview(idx)

    def _on_offset_slider(self, val):
        if self.current_signal is None:
            return
        w_idx = int(val)
        start = w_idx * SEGMENT_LEN
        end = start + SEGMENT_LEN
        if end <= len(self.current_signal):
            self.current_window = self.current_signal[start:end]
            self.current_offset = start
            self.lbl_offset_val.configure(text=f"{start / SAMPLING_RATE:.1f}s ({w_idx + 1}/16)")
            self._update_ecg_plot()

    def _plot_full_dataset_preview(self, record_idx):
        if self.raw_signals is None:
            return
        self.ax_data_full.clear()
        self._format_ecg_axes(self.ax_data_full)
        sig = self.raw_signals[record_idx]
        t = np.arange(len(sig)) / SAMPLING_RATE
        self.ax_data_full.plot(t, sig, color="#40c4ff", linewidth=0.6)
        label = self.raw_labels[record_idx]
        self.ax_data_full.set_title(f"Record #{record_idx:03d} Full Signal (512s) — Ground Truth: {label}", color="#00e5ff", fontsize=11)
        self.ax_data_full.set_xlabel("Time (seconds)", color="#90caf9")
        self.ax_data_full.set_ylabel("Amplitude", color="#90caf9")
        self.canvas_data.draw_idle()

    def _on_plot_mode_change(self, mode):
        self._update_ecg_plot()

    def _update_ecg_plot(self):
        if self.current_window is None:
            return

        mode = self.view_mode_seg.get()
        self.ax_ecg.clear()
        self._format_ecg_axes(self.ax_ecg)

        # Normalize window for display and inference
        mu, sigma = self.current_window.mean(), self.current_window.std()
        norm_window = (self.current_window - mu) / (sigma + 1e-8)

        if mode == "Full Window (32s)":
            t = np.arange(len(norm_window)) / SAMPLING_RATE
            self.ax_ecg.plot(t, norm_window, color="#00e676", linewidth=1.1, label="Lead-II ECG")

            # Detect R-peaks for visual feedback & Heart Rate
            peaks, _ = find_peaks(norm_window, distance=int(SAMPLING_RATE * 0.4), prominence=0.6)
            if len(peaks) > 1:
                self.ax_ecg.plot(t[peaks], norm_window[peaks], "ro", markersize=5, label="Detected R-peaks")
                # Calculate HR
                rr_intervals = np.diff(peaks) / SAMPLING_RATE  # seconds
                avg_rr_sec = np.mean(rr_intervals)
                bpm = 60.0 / avg_rr_sec if avg_rr_sec > 0 else 0
                self.lbl_hr.configure(text=f"Heart Rate: {bpm:.1f} BPM")
                self.lbl_rr.configure(text=f"Avg RR: {avg_rr_sec * 1000:.0f} ms")

            self.ax_ecg.set_title(f"32-Second Diagnostic Window (4,096 samples @ 128 Hz)", color="#00e5ff", fontsize=11)
            self.ax_ecg.legend(loc="upper right", facecolor="#131722", edgecolor="#263238", labelcolor="#90caf9", fontsize=8)

        elif mode == "Zoomed Beats (5s)":
            n_samples = int(5 * SAMPLING_RATE)
            zoom_win = norm_window[:n_samples]
            t = np.arange(len(zoom_win)) / SAMPLING_RATE
            self.ax_ecg.plot(t, zoom_win, color="#69f0ae", linewidth=1.4)
            peaks, _ = find_peaks(zoom_win, distance=int(SAMPLING_RATE * 0.4), prominence=0.6)
            if len(peaks) > 0:
                self.ax_ecg.plot(t[peaks], zoom_win[peaks], "ro", markersize=6)
            self.ax_ecg.set_title("High-Resolution Zoomed Waveform (5 Seconds)", color="#00e5ff", fontsize=11)

        elif mode == "Power Spectrum (FFT)":
            fft_vals = np.abs(np.fft.rfft(norm_window))
            freqs = np.fft.rfftfreq(len(norm_window), d=1.0 / SAMPLING_RATE)
            self.ax_ecg.plot(freqs, fft_vals, color="#ffd740", linewidth=1.0)
            self.ax_ecg.set_title("Fast Fourier Transform (Frequency Spectrum 0 - 64 Hz)", color="#00e5ff", fontsize=11)
            self.ax_ecg.set_xlabel("Frequency (Hz)", color="#90caf9")
            self.ax_ecg.set_ylabel("Power Magnitude", color="#90caf9")

        self.canvas_ecg.draw_idle()

    # =========================================================================
    # Live Streaming Simulation
    # =========================================================================
    def _toggle_stream(self):
        if not self.is_streaming:
            self.is_streaming = True
            self.btn_stream.configure(text="⏸ Pause Stream", fg_color="#ff9100", hover_color="#ff6d00")
            self.stream_cursor = 0
            self.stream_thread = threading.Thread(target=self._stream_worker, daemon=True)
            self.stream_thread.start()
        else:
            self.is_streaming = False
            self.btn_stream.configure(text="▶ Stream ECG", fg_color="#00c853", hover_color="#00a844")

    def _on_speed_change(self, speed_str):
        self.stream_speed = float(speed_str.replace("x", ""))

    def _stream_worker(self):
        if self.current_signal is None:
            return
        sig_len = len(self.current_signal)
        window_size = 512  # 4 seconds streaming window
        step = 16

        while self.is_streaming:
            self.stream_cursor = (self.stream_cursor + step) % (sig_len - window_size)
            sub = self.current_signal[self.stream_cursor:self.stream_cursor + window_size]

            # Render on UI thread
            self.after(0, lambda w=sub: self._render_streaming_frame(w))
            time.sleep(0.05 / self.stream_speed)

    def _render_streaming_frame(self, sub_window):
        if not self.is_streaming:
            return
        self.ax_ecg.clear()
        self._format_ecg_axes(self.ax_ecg)

        mu, sigma = sub_window.mean(), sub_window.std()
        norm = (sub_window - mu) / (sigma + 1e-8)
        t = np.arange(len(norm)) / SAMPLING_RATE
        self.ax_ecg.plot(t, norm, color="#00e676", linewidth=1.5)
        self.ax_ecg.set_title(f"Live Monitor Stream (Speed {self.stream_speed}x)", color="#00e5ff", fontsize=11)
        self.canvas_ecg.draw_idle()

    # =========================================================================
    # Inference / Prediction
    # =========================================================================
    def _run_inference_current_window(self):
        if self.current_window is None:
            messagebox.showwarning("Warning", "No active ECG window available.")
            return

        if not self.model_loaded or self.loaded_model is None:
            # Try loading model
            if os.path.exists(MODEL_PATH):
                try:
                    import tensorflow as tf
                    self.loaded_model = tf.keras.models.load_model(MODEL_PATH)
                    self.model_loaded = True
                    self.lbl_status_model.configure(text="● Model: Ready ✓", text_color="#00e676")
                except Exception as e:
                    messagebox.showerror("Model Error", f"Failed to load model: {e}")
                    return
            else:
                messagebox.showinfo("Model Required", "No trained model found. Please run Training first in Tab 3.")
                return

        # Prepare input
        signal = self.current_window.copy()
        if len(signal) != SEGMENT_LEN:
            if len(signal) > SEGMENT_LEN:
                signal = signal[:SEGMENT_LEN]
            else:
                signal = np.pad(signal, (0, SEGMENT_LEN - len(signal)), mode="constant")

        mu, sigma = signal.mean(), signal.std()
        signal = (signal - mu) / (sigma + 1e-8)
        X_in = signal.reshape(1, SEGMENT_LEN, 1)

        try:
            probs = self.loaded_model.predict(X_in, verbose=0)[0]
            pred_idx = int(np.argmax(probs))
            pred_class = CLASS_NAMES[pred_idx]
            conf = float(probs[pred_idx])

            # Update UI
            color = "#ff5252" if pred_class == "ARR" else ("#ffab00" if pred_class == "CHF" else "#00e676")
            name_map = {"ARR": "ARRHYTHMIA (ARR)", "CHF": "HEART FAILURE (CHF)", "NSR": "NORMAL SINUS RHYTHM (NSR)"}
            self.badge_prediction.configure(text=f"{name_map[pred_class]}  ({conf * 100:.1f}%)", fg_color=color)

            self.bar_arr.set(probs[0])
            self.lbl_prob_arr.configure(text=f"{probs[0] * 100:.1f}%")

            self.bar_chf.set(probs[1])
            self.lbl_prob_chf.configure(text=f"{probs[1] * 100:.1f}%")

            self.bar_nsr.set(probs[2])
            self.lbl_prob_nsr.configure(text=f"{probs[2] * 100:.1f}%")

        except Exception as e:
            messagebox.showerror("Inference Error", str(e))

    # =========================================================================
    # Training Pipeline
    # =========================================================================
    def _on_train_mode_change(self, mode):
        if mode == "Quick Test":
            self.slider_train_epochs.set(2)
            self.lbl_train_epochs.configure(text="2")
            self.slider_train_samples.set(60)
            self.lbl_train_samples.configure(text="60")
        elif mode == "Full 5-Fold CV":
            self.slider_train_epochs.set(40)
            self.lbl_train_epochs.configure(text="40")
            self.slider_train_samples.set(300)
            self.lbl_train_samples.configure(text="300")

    def _start_training(self):
        if self.is_training:
            return
        self.is_training = True
        self.cancel_training = False

        self.btn_start_train.configure(state="disabled")
        self.btn_cancel_train.configure(state="normal")
        self.train_prog_bar.set(0)
        self.lbl_train_status.configure(text="Status: Initializing dataset...", text_color="#00e5ff")
        self.txt_train_log.delete("1.0", "end")

        epochs = int(self.slider_train_epochs.get())
        batch_size = int(self.slider_train_batch.get())
        samples_per_class = int(self.slider_train_samples.get())

        self.train_thread = threading.Thread(
            target=self._training_worker_thread,
            args=(epochs, batch_size, samples_per_class),
            daemon=True
        )
        self.train_thread.start()

    def _cancel_training(self):
        self.cancel_training = True
        self.lbl_train_status.configure(text="Status: Cancelling...", text_color="#ff5252")

    def _training_worker_thread(self, epochs, batch_size, samples_per_class):
        try:
            import tensorflow as tf
            from tensorflow.keras.optimizers import AdamW
            from tensorflow.keras.losses import CategoricalCrossentropy
            from tensorflow.keras.callbacks import EarlyStopping, ReduceLROnPlateau, ModelCheckpoint
            from tensorflow.keras.utils import to_categorical
            from sklearn.model_selection import StratifiedKFold, train_test_split
            from train import evaluate_fold

            self.train_queue.put({"type": "log", "text": "Loading & segmenting balanced dataset...\n"})
            X, y = get_dataset(data_dir=DATA_DIR, samples_per_class=samples_per_class)
            self.train_queue.put({"type": "log", "text": f"Dataset ready: X={X.shape}, y={y.shape}\n"})

            os.makedirs(RESULTS_DIR, exist_ok=True)
            y_cat_all = to_categorical(y, num_classes=3)
            skf = StratifiedKFold(n_splits=5, shuffle=True, random_state=42)

            fold_metrics = []
            loss_history, val_loss_history = [], []
            acc_history, val_acc_history = [], []

            for fold_idx, (train_idx, val_idx) in enumerate(skf.split(X, y), start=1):
                if self.cancel_training:
                    self.train_queue.put({"type": "cancelled"})
                    return

                self.train_queue.put({"type": "status", "text": f"Running 5-Fold CV: Fold {fold_idx}/5", "progress": fold_idx / 6.0})
                self.train_queue.put({"type": "log", "text": f"\n--- Fold {fold_idx}/5 ---\n"})

                tf.keras.backend.clear_session()
                X_train, X_val = X[train_idx], X[val_idx]
                y_train, y_val = y_cat_all[train_idx], y_cat_all[val_idx]
                y_val_int = y[val_idx]

                model = build_cnn_vit_model(X.shape[1:], num_classes=3)
                model.compile(
                    optimizer=AdamW(learning_rate=3e-4, weight_decay=1e-5, clipnorm=1.0),
                    loss=CategoricalCrossentropy(label_smoothing=0.05),
                    metrics=["accuracy"],
                )

                class GUICallback(tf.keras.callbacks.Callback):
                    def __init__(cb_self, app_queue):
                        super().__init__()
                        cb_self.q = app_queue

                    def on_epoch_end(cb_self, epoch, logs=None):
                        logs = logs or {}
                        cb_self.q.put({
                            "type": "epoch_metrics",
                            "loss": logs.get("loss", 0),
                            "val_loss": logs.get("val_loss", 0),
                            "acc": logs.get("accuracy", 0),
                            "val_acc": logs.get("val_accuracy", 0),
                        })

                history = model.fit(
                    X_train, y_train,
                    validation_data=(X_val, y_val),
                    epochs=epochs, batch_size=batch_size, verbose=0,
                    callbacks=[
                        GUICallback(self.train_queue),
                        EarlyStopping(monitor="val_loss", patience=5, restore_best_weights=True),
                        ReduceLROnPlateau(monitor="val_loss", factor=0.5, patience=3, verbose=0, min_lr=1e-6),
                    ],
                )

                metrics = evaluate_fold(model, X_val, y_val_int, y_val, fold_idx, RESULTS_DIR)
                fold_metrics.append(metrics)
                self.train_queue.put({"type": "log", "text": f"Fold {fold_idx} Acc: {metrics['accuracy']:.4f}, Loss: {metrics['loss']:.4f}\n"})

            # Train final model
            self.train_queue.put({"type": "status", "text": "Training Final Consolidated Model...", "progress": 0.9})
            tf.keras.backend.clear_session()

            X_train, X_val, y_train, y_val = train_test_split(X, y_cat_all, test_size=0.2, stratify=y, random_state=42)
            final_model = build_cnn_vit_model(X_train.shape[1:], num_classes=3)
            final_model.compile(
                optimizer=AdamW(learning_rate=3e-4, weight_decay=1e-5, clipnorm=1.0),
                loss=CategoricalCrossentropy(label_smoothing=0.05),
                metrics=["accuracy"],
            )

            final_model.fit(
                X_train, y_train, validation_data=(X_val, y_val),
                epochs=epochs, batch_size=batch_size, verbose=0,
                callbacks=[ModelCheckpoint(filepath=MODEL_PATH, monitor="val_accuracy", save_best_only=True, verbose=0)]
            )
            final_metrics = evaluate_fold(final_model, X_val, np.argmax(y_val, axis=1), y_val, "final", RESULTS_DIR)
            final_model.save(MODEL_PATH)

            avg_cv = {f"avg_{k}": float(np.mean([m[k] for m in fold_metrics])) for k in fold_metrics[0].keys()}
            summary = {
                "fold_metrics": fold_metrics,
                "average_cv": avg_cv,
                "best_hyperparameters": {"dropout": 0.2, "learning_rate": 3e-4, "weight_decay": 1e-5},
                "final_metrics": final_metrics,
            }
            with open(SUMMARY_PATH, "w") as f:
                json.dump(summary, f, indent=4)

            self.train_queue.put({"type": "complete", "summary": summary})

        except Exception as e:
            traceback.print_exc()
            self.train_queue.put({"type": "error", "error": str(e)})

    def _check_queue(self):
        try:
            while not self.train_queue.empty():
                msg = self.train_queue.get_nowait()
                m_type = msg.get("type")

                if m_type == "log":
                    self.txt_train_log.insert("end", msg.get("text", ""))
                    self.txt_train_log.see("end")

                elif m_type == "status":
                    self.lbl_train_status.configure(text=msg.get("text", ""))
                    self.train_prog_bar.set(msg.get("progress", 0))

                elif m_type == "epoch_metrics":
                    # Update live curves
                    loss = msg.get("loss")
                    val_loss = msg.get("val_loss")
                    acc = msg.get("acc")
                    val_acc = msg.get("val_acc")

                    self.ax_train_loss.plot(len(self.ax_train_loss.lines), loss, "b.")
                    self.ax_train_loss.plot(len(self.ax_train_loss.lines), val_loss, "r.")
                    self.ax_train_acc.plot(len(self.ax_train_acc.lines), acc, "b.")
                    self.ax_train_acc.plot(len(self.ax_train_acc.lines), val_acc, "g.")
                    self.canvas_train.draw_idle()

                elif m_type == "complete":
                    self.is_training = False
                    self.btn_start_train.configure(state="normal")
                    self.btn_cancel_train.configure(state="disabled")
                    self.train_prog_bar.set(1.0)
                    self.lbl_train_status.configure(text="Status: Training Complete! Model saved.", text_color="#00e676")
                    self.lbl_status_model.configure(text="● Model: Ready ✓", text_color="#00e676")
                    self.model_loaded = True
                    self._load_saved_results()
                    messagebox.showinfo("Success", "ECG-ResViT Training pipeline finished successfully!")

                elif m_type == "cancelled":
                    self.is_training = False
                    self.btn_start_train.configure(state="normal")
                    self.btn_cancel_train.configure(state="disabled")
                    self.lbl_train_status.configure(text="Status: Training Cancelled", text_color="#ffab00")

                elif m_type == "error":
                    self.is_training = False
                    self.btn_start_train.configure(state="normal")
                    self.btn_cancel_train.configure(state="disabled")
                    self.lbl_train_status.configure(text=f"Status: Error - {msg.get('error')}", text_color="#ff5252")
                    messagebox.showerror("Training Error", msg.get("error"))

        except queue.Empty:
            pass
        finally:
            self.after(100, self._check_queue)

    # =========================================================================
    # Evaluation Results Loading
    # =========================================================================
    def _update_metric_cards(self, m, prefix=""):
        if not m:
            for k in self.metric_cards:
                self.metric_cards[k].configure(text="—")
            return

        acc = m.get("accuracy", m.get("avg_accuracy", 0))
        loss = m.get("loss", m.get("avg_loss", 0))
        prec = m.get("precision", m.get("avg_precision", 0))
        rec = m.get("recall", m.get("avg_recall", 0))
        f1 = m.get("f1", m.get("avg_f1", 0))
        auc = m.get("roc_auc", m.get("avg_roc_auc", 0))
        spec = m.get("specificity", m.get("avg_specificity", 0))

        self.metric_cards["acc"].configure(text=f"{acc * 100:.1f}%")
        self.metric_cards["loss"].configure(text=f"{loss:.4f}")
        self.metric_cards["prec"].configure(text=f"{prec * 100:.1f}%")
        self.metric_cards["rec"].configure(text=f"{rec * 100:.1f}%")
        self.metric_cards["f1"].configure(text=f"{f1:.3f}")
        self.metric_cards["auc"].configure(text=f"{auc:.3f}")
        self.metric_cards["spec"].configure(text=f"{spec * 100:.1f}%")

        prefix_str = f"{prefix} " if prefix else ""
        if "acc" in self.metric_title_labels:
            self.metric_title_labels["acc"].configure(text=f"{prefix_str}Accuracy")
            self.metric_title_labels["loss"].configure(text=f"{prefix_str}Loss")
            self.metric_title_labels["prec"].configure(text=f"{prefix_str}Precision")
            self.metric_title_labels["rec"].configure(text=f"{prefix_str}Recall")
            self.metric_title_labels["f1"].configure(text=f"{prefix_str}F1 Score")
            self.metric_title_labels["auc"].configure(text=f"{prefix_str}ROC AUC")
            self.metric_title_labels["spec"].configure(text=f"{prefix_str}Specificity")

    def _open_image_externally(self, path):
        try:
            if sys.platform == "win32":
                os.startfile(path)
            else:
                import subprocess
                subprocess.Popen(["xdg-open", path])
        except Exception as e:
            messagebox.showerror("Error", f"Failed to open image:\n{e}")

    def _load_saved_results(self):
        if not os.path.exists(SUMMARY_PATH):
            self._on_results_fold_change(self.results_fold_seg.get())
            return
        try:
            with open(SUMMARY_PATH) as f:
                self.saved_results_data = json.load(f)
            self._on_results_fold_change(self.results_fold_seg.get())
        except Exception as e:
            print("Failed to load results summary:", e)

    def _on_results_fold_change(self, choice=None):
        if choice is None:
            choice = self.results_fold_seg.get()

        for widget in self.results_scroll.winfo_children():
            widget.destroy()
        self._results_images_cache.clear()

        data = self.saved_results_data
        fold_metrics_list = data.get("fold_metrics", []) if data else []
        avg_cv = data.get("average_cv", {}) if data else {}
        final_m = data.get("final_metrics", {}) if data else {}

        if choice == "All 5 Folds":
            self._update_metric_cards(avg_cv, prefix="Avg CV")
            folds_to_show = [("1", "Fold 1"), ("2", "Fold 2"), ("3", "Fold 3"), ("4", "Fold 4"), ("5", "Fold 5")]
        elif choice == "Final Model":
            self._update_metric_cards(final_m, prefix="Final")
            folds_to_show = [("final", "Final Consolidated Model")]
        else:
            try:
                fold_num = int(choice.split()[1])
                fold_idx = fold_num - 1
                f_metrics = fold_metrics_list[fold_idx] if fold_idx < len(fold_metrics_list) else None
                self._update_metric_cards(f_metrics, prefix=f"Fold {fold_num}")
                folds_to_show = [(str(fold_num), f"Fold {fold_num}")]
            except Exception:
                folds_to_show = [(choice.lower().replace(" ", "").replace("fold", ""), choice)]

        graph_type = self.results_type_seg.get()

        has_any_files = False
        for fold_key, _ in folds_to_show:
            cm = os.path.join(RESULTS_DIR, f"fold{fold_key}_confusion_matrix.png")
            roc = os.path.join(RESULTS_DIR, f"fold{fold_key}_roc_curve.png")
            if os.path.exists(cm) or os.path.exists(roc):
                has_any_files = True
                break

        if not has_any_files:
            empty_frame = ctk.CTkFrame(self.results_scroll, fg_color="#181d29", corner_radius=10)
            empty_frame.pack(fill="both", expand=True, padx=20, pady=40)
            ctk.CTkLabel(
                empty_frame,
                text="📊 No evaluation graphs found for this selection.\n\nPlease train the model in the '🚀 Model Training' tab\nor click '🔄 Reload Summary'.",
                font=ctk.CTkFont(size=14),
                text_color="#90caf9",
                justify="center"
            ).pack(pady=40)
            return

        for fold_key, fold_title in folds_to_show:
            card = ctk.CTkFrame(self.results_scroll, fg_color="#181d29", corner_radius=10)
            card.pack(fill="x", expand=True, padx=5, pady=8)

            header = ctk.CTkFrame(card, fg_color="#202738", corner_radius=8)
            header.pack(fill="x", padx=10, pady=(10, 8))

            is_final = fold_key == "final"
            ctk.CTkLabel(
                header,
                text=f"📌 {fold_title}",
                font=ctk.CTkFont(size=14, weight="bold"),
                text_color="#69f0ae" if is_final else "#00e5ff"
            ).pack(side="left", padx=10, pady=6)

            f_stat = None
            if is_final:
                f_stat = final_m
            else:
                try:
                    idx = int(fold_key) - 1
                    if idx < len(fold_metrics_list):
                        f_stat = fold_metrics_list[idx]
                except Exception:
                    pass

            if f_stat:
                acc = f_stat.get("accuracy", 0) * 100
                loss = f_stat.get("loss", 0)
                f1 = f_stat.get("f1", 0)
                auc = f_stat.get("roc_auc", 0)
                stat_str = f"Accuracy: {acc:.1f}%   |   Loss: {loss:.4f}   |   F1: {f1:.3f}   |   AUC: {auc:.3f}"
                ctk.CTkLabel(
                    header,
                    text=stat_str,
                    font=ctk.CTkFont(family="Consolas", size=11, weight="bold"),
                    text_color="#ffd54f"
                ).pack(side="right", padx=10, pady=6)

            cm_path = os.path.join(RESULTS_DIR, f"fold{fold_key}_confusion_matrix.png")
            roc_path = os.path.join(RESULTS_DIR, f"fold{fold_key}_roc_curve.png")

            show_cm = graph_type in ["Both (CM & ROC)", "Confusion Matrix"]
            show_roc = graph_type in ["Both (CM & ROC)", "ROC Curve"]

            plots_frame = ctk.CTkFrame(card, fg_color="transparent")
            plots_frame.pack(fill="x", expand=True, padx=10, pady=(0, 10))

            is_both = show_cm and show_roc
            cm_size = (460, 370) if is_both else (600, 480)
            roc_size = (490, 370) if is_both else (650, 480)

            if show_cm:
                cm_box = ctk.CTkFrame(plots_frame, fg_color="#131722", corner_radius=8)
                if is_both:
                    cm_box.pack(side="left", fill="both", expand=True, padx=(0, 5), pady=5)
                else:
                    cm_box.pack(fill="both", expand=True, padx=5, pady=5)

                top_bar_cm = ctk.CTkFrame(cm_box, fg_color="transparent")
                top_bar_cm.pack(fill="x", padx=8, pady=(6, 2))
                ctk.CTkLabel(
                    top_bar_cm,
                    text=f"Confusion Matrix — {fold_title}",
                    font=ctk.CTkFont(size=12, weight="bold"),
                    text_color="#90caf9"
                ).pack(side="left")

                if os.path.exists(cm_path):
                    btn_open = ctk.CTkButton(
                        top_bar_cm, text="🔍 Fullscreen", width=85, height=22, font=ctk.CTkFont(size=10),
                        fg_color="#202738", hover_color="#2c384e",
                        command=lambda p=cm_path: self._open_image_externally(p)
                    )
                    btn_open.pack(side="right")

                    try:
                        pil_img = Image.open(cm_path)
                        ctk_img = ctk.CTkImage(light_image=pil_img, dark_image=pil_img, size=cm_size)
                        self._results_images_cache.append(ctk_img)
                        img_lbl = ctk.CTkLabel(cm_box, text="", image=ctk_img)
                        img_lbl.pack(padx=5, pady=5)
                    except Exception as err:
                        ctk.CTkLabel(cm_box, text=f"Error loading CM image: {err}", text_color="#ff5252").pack(pady=40)
                else:
                    ctk.CTkLabel(cm_box, text="No Confusion Matrix Image Found", text_color="#ff5252").pack(pady=40)

            if show_roc:
                roc_box = ctk.CTkFrame(plots_frame, fg_color="#131722", corner_radius=8)
                if is_both:
                    roc_box.pack(side="right", fill="both", expand=True, padx=(5, 0), pady=5)
                else:
                    roc_box.pack(fill="both", expand=True, padx=5, pady=5)

                top_bar_roc = ctk.CTkFrame(roc_box, fg_color="transparent")
                top_bar_roc.pack(fill="x", padx=8, pady=(6, 2))
                ctk.CTkLabel(
                    top_bar_roc,
                    text=f"Multi-Class ROC Curve — {fold_title}",
                    font=ctk.CTkFont(size=12, weight="bold"),
                    text_color="#90caf9"
                ).pack(side="left")

                if os.path.exists(roc_path):
                    btn_open = ctk.CTkButton(
                        top_bar_roc, text="🔍 Fullscreen", width=85, height=22, font=ctk.CTkFont(size=10),
                        fg_color="#202738", hover_color="#2c384e",
                        command=lambda p=roc_path: self._open_image_externally(p)
                    )
                    btn_open.pack(side="right")

                    try:
                        pil_img = Image.open(roc_path)
                        ctk_img = ctk.CTkImage(light_image=pil_img, dark_image=pil_img, size=roc_size)
                        self._results_images_cache.append(ctk_img)
                        img_lbl = ctk.CTkLabel(roc_box, text="", image=ctk_img)
                        img_lbl.pack(padx=5, pady=5)
                    except Exception as err:
                        ctk.CTkLabel(roc_box, text=f"Error loading ROC image: {err}", text_color="#ff5252").pack(pady=40)
                else:
                    ctk.CTkLabel(roc_box, text="No ROC Curve Image Found", text_color="#ff5252").pack(pady=40)

    def _on_filter_records(self, choice):
        if self.raw_signals is None:
            return
        target = None if choice.startswith("All") else choice[:3]
        for widget in self.record_scroll.winfo_children():
            widget.destroy()

        for idx, label in enumerate(self.raw_labels):
            if target is None or label == target:
                color = "#ff5252" if label == "ARR" else ("#ffab00" if label == "CHF" else "#00e676")
                btn = ctk.CTkButton(
                    self.record_scroll,
                    text=f"Record #{idx:03d} — {label}",
                    fg_color="#202738",
                    hover_color="#2c384e",
                    text_color=color,
                    anchor="w",
                    command=lambda i=idx: self._on_select_record_from_list(i)
                )
                btn.pack(fill="x", pady=2)


if __name__ == "__main__":
    app = ECGDesktopApp()
    app.mainloop()
