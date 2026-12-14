"""
GUI for Signal Processing Functions
Provides interface for Moving Average, Derivatives, Convolution, and Fourier Transform
"""
import tkinter as tk
from tkinter import ttk, filedialog, messagebox, scrolledtext, simpledialog
import matplotlib
matplotlib.use('TkAgg')
from matplotlib.figure import Figure
from matplotlib.backends.backend_tkagg import FigureCanvasTkAgg, NavigationToolbar2Tk
import numpy as np
from functions import (
    ReadSignalFile,
    MovingAverage,
    FirstDerivative,
    SecondDerivative,
    Convolve,
    AddSignals,
    MultiplySignal,
    SubtractSignals,
    ShiftSignal,
    FoldSignal,
    DFT,
    IDFT,
)


class SignalProcessingGUI:
    def __init__(self, root):
        self.root = root
        self.root.title("Signal Processing Toolkit")
        self.root.geometry("1200x800")
        self.root.minsize(1000, 700)

        # Signal state
        self.signal1 = None      # Primary signal (indices, samples)
        self.signal2 = None      # Secondary signal (for convolution, etc.)
        self.result_signal = None  # Operation result
        self.freq_data = None    # DFT result: (frequencies, amplitudes, phases)

        # UI state
        self.view_mode = "signal1"  # Current view mode
        self.plot_axes = None       # Current matplotlib axes (for subplots)

        self._build_ui()
        self._setup_plot()

    # ============================================================
    # UI BUILDING
    # ============================================================
    def _build_ui(self):
        # Main layout: left panel for controls, right for plot
        main_frame = ttk.PanedWindow(self.root, orient=tk.HORIZONTAL)
        main_frame.pack(fill=tk.BOTH, expand=True, padx=5, pady=5)

        # Left control panel
        control_frame = ttk.Frame(main_frame, width=350)
        main_frame.add(control_frame, weight=0)

        # Right plot panel
        plot_frame = ttk.Frame(main_frame)
        main_frame.add(plot_frame, weight=1)

        self._build_control_panel(control_frame)
        self._build_plot_panel(plot_frame)
        self._build_status_bar()

    def _build_control_panel(self, parent):
        notebook = ttk.Notebook(parent)
        notebook.pack(fill=tk.BOTH, expand=True, padx=5, pady=5)

        # Tab 1: File Operations
        file_tab = ttk.Frame(notebook)
        notebook.add(file_tab, text="Files")
        self._build_file_tab(file_tab)

        # Tab 2: Moving Average
        ma_tab = ttk.Frame(notebook)
        notebook.add(ma_tab, text="Moving Average")
        self._build_ma_tab(ma_tab)

        # Tab 3: Derivatives
        deriv_tab = ttk.Frame(notebook)
        notebook.add(deriv_tab, text="Derivatives")
        self._build_deriv_tab(deriv_tab)

        # Tab 4: Convolution
        conv_tab = ttk.Frame(notebook)
        notebook.add(conv_tab, text="Convolution")
        self._build_conv_tab(conv_tab)

        # Tab 5: Fourier Transform
        ft_tab = ttk.Frame(notebook)
        notebook.add(ft_tab, text="Fourier Transform")
        self._build_ft_tab(ft_tab)

        # Tab 6: Other Operations
        other_tab = ttk.Frame(notebook)
        notebook.add(other_tab, text="Other Ops")
        self._build_other_tab(other_tab)

        # Results display
        results_frame = ttk.LabelFrame(parent, text="Signal Info / Results")
        results_frame.pack(fill=tk.BOTH, expand=True, padx=5, pady=5)

        self.results_text = scrolledtext.ScrolledText(results_frame, height=10, wrap=tk.WORD)
        self.results_text.pack(fill=tk.BOTH, expand=True, padx=5, pady=5)

    def _build_file_tab(self, parent):
        # Signal 1
        s1_frame = ttk.LabelFrame(parent, text="Signal 1 (Primary)")
        s1_frame.pack(fill=tk.X, padx=5, pady=5)
        ttk.Button(s1_frame, text="Load Signal 1", command=self.load_signal1).pack(fill=tk.X, padx=5, pady=5)
        self.s1_info_label = ttk.Label(s1_frame, text="No signal loaded", foreground="gray")
        self.s1_info_label.pack(padx=5, pady=5)

        # Signal 2
        s2_frame = ttk.LabelFrame(parent, text="Signal 2 (Secondary)")
        s2_frame.pack(fill=tk.X, padx=5, pady=5)
        ttk.Button(s2_frame, text="Load Signal 2", command=self.load_signal2).pack(fill=tk.X, padx=5, pady=5)
        self.s2_info_label = ttk.Label(s2_frame, text="No signal loaded", foreground="gray")
        self.s2_info_label.pack(padx=5, pady=5)

        # Generate test signal
        gen_frame = ttk.LabelFrame(parent, text="Generate Test Signal")
        gen_frame.pack(fill=tk.X, padx=5, pady=5)

        ttk.Label(gen_frame, text="Type:").grid(row=0, column=0, padx=5, pady=5, sticky=tk.W)
        self.gen_type = ttk.Combobox(gen_frame, values=["Sine", "Cosine", "Step", "Ramp", "Impulse", "Noise"], state="readonly")
        self.gen_type.current(0)
        self.gen_type.grid(row=0, column=1, padx=5, pady=5, sticky=tk.EW)
        self.gen_type.bind("<<ComboboxSelected>>", self._on_gen_type_change)

        ttk.Label(gen_frame, text="Length:").grid(row=1, column=0, padx=5, pady=5, sticky=tk.W)
        self.gen_length = tk.Spinbox(gen_frame, from_=10, to=1000, increment=1)
        self.gen_length.delete(0, tk.END)
        self.gen_length.insert(0, "50")
        self.gen_length.grid(row=1, column=1, padx=5, pady=5, sticky=tk.EW)

        self._build_dynamic_param_frames(gen_frame)

        ttk.Button(gen_frame, text="Generate as Signal 1", command=lambda: self.generate_signal(1)).grid(row=10, column=0, columnspan=2, padx=5, pady=5, sticky=tk.EW)
        ttk.Button(gen_frame, text="Generate as Signal 2", command=lambda: self.generate_signal(2)).grid(row=11, column=0, columnspan=2, padx=5, pady=5, sticky=tk.EW)
        gen_frame.columnconfigure(1, weight=1)

        # Save result
        save_frame = ttk.LabelFrame(parent, text="Save Result")
        save_frame.pack(fill=tk.X, padx=5, pady=5)
        ttk.Button(save_frame, text="Save Result to File", command=self.save_result).pack(fill=tk.X, padx=5, pady=5)

    def _build_dynamic_param_frames(self, parent):
        self.param_frames = {}

        # Sine/Cosine parameters: Frequency + Phase
        sine_frame = ttk.Frame(parent)
        self.param_frames["Sine"] = sine_frame
        self.param_frames["Cosine"] = sine_frame
        ttk.Label(sine_frame, text="Frequency (cycles):").grid(row=0, column=0, padx=5, pady=5, sticky=tk.W)
        self.gen_freq = tk.Spinbox(sine_frame, from_=0.1, to=50.0, increment=0.1, format="%.1f")
        self.gen_freq.delete(0, tk.END)
        self.gen_freq.insert(0, "1.0")
        self.gen_freq.grid(row=0, column=1, padx=5, pady=5, sticky=tk.EW)
        ttk.Label(sine_frame, text="Phase (radians):").grid(row=1, column=0, padx=5, pady=5, sticky=tk.W)
        self.gen_phase = tk.Spinbox(sine_frame, from_=0.0, to=6.28, increment=0.1, format="%.2f")
        self.gen_phase.delete(0, tk.END)
        self.gen_phase.insert(0, "0.0")
        self.gen_phase.grid(row=1, column=1, padx=5, pady=5, sticky=tk.EW)
        sine_frame.columnconfigure(1, weight=1)

        # Step parameters: Threshold position
        step_frame = ttk.Frame(parent)
        self.param_frames["Step"] = step_frame
        ttk.Label(step_frame, text="Step Position (0-1):").grid(row=0, column=0, padx=5, pady=5, sticky=tk.W)
        self.gen_step_pos = tk.Spinbox(step_frame, from_=0.0, to=1.0, increment=0.1, format="%.1f")
        self.gen_step_pos.delete(0, tk.END)
        self.gen_step_pos.insert(0, "0.5")
        self.gen_step_pos.grid(row=0, column=1, padx=5, pady=5, sticky=tk.EW)
        step_frame.columnconfigure(1, weight=1)

        # Ramp parameters: Start and End values
        ramp_frame = ttk.Frame(parent)
        self.param_frames["Ramp"] = ramp_frame
        ttk.Label(ramp_frame, text="Start Value:").grid(row=0, column=0, padx=5, pady=5, sticky=tk.W)
        self.gen_ramp_start = tk.Spinbox(ramp_frame, from_=-10.0, to=10.0, increment=0.1, format="%.1f")
        self.gen_ramp_start.delete(0, tk.END)
        self.gen_ramp_start.insert(0, "0.0")
        self.gen_ramp_start.grid(row=0, column=1, padx=5, pady=5, sticky=tk.EW)
        ttk.Label(ramp_frame, text="End Value:").grid(row=1, column=0, padx=5, pady=5, sticky=tk.W)
        self.gen_ramp_end = tk.Spinbox(ramp_frame, from_=-10.0, to=10.0, increment=0.1, format="%.1f")
        self.gen_ramp_end.delete(0, tk.END)
        self.gen_ramp_end.insert(0, "1.0")
        self.gen_ramp_end.grid(row=1, column=1, padx=5, pady=5, sticky=tk.EW)
        ramp_frame.columnconfigure(1, weight=1)

        # Impulse parameters: Position
        impulse_frame = ttk.Frame(parent)
        self.param_frames["Impulse"] = impulse_frame
        ttk.Label(impulse_frame, text="Impulse Position (0-1):").grid(row=0, column=0, padx=5, pady=5, sticky=tk.W)
        self.gen_impulse_pos = tk.Spinbox(impulse_frame, from_=0.0, to=1.0, increment=0.1, format="%.1f")
        self.gen_impulse_pos.delete(0, tk.END)
        self.gen_impulse_pos.insert(0, "0.5")
        self.gen_impulse_pos.grid(row=0, column=1, padx=5, pady=5, sticky=tk.EW)
        impulse_frame.columnconfigure(1, weight=1)

        # Noise parameters: Standard deviation
        noise_frame = ttk.Frame(parent)
        self.param_frames["Noise"] = noise_frame
        ttk.Label(noise_frame, text="Std Deviation:").grid(row=0, column=0, padx=5, pady=5, sticky=tk.W)
        self.gen_noise_std = tk.Spinbox(noise_frame, from_=0.01, to=10.0, increment=0.1, format="%.2f")
        self.gen_noise_std.delete(0, tk.END)
        self.gen_noise_std.insert(0, "1.0")
        self.gen_noise_std.grid(row=0, column=1, padx=5, pady=5, sticky=tk.EW)
        noise_frame.columnconfigure(1, weight=1)

        # Place all frames at the same grid position, initially hidden
        for frame in self.param_frames.values():
            frame.grid(row=2, column=0, columnspan=2, padx=5, pady=5, sticky=tk.EW)
            frame.grid_remove()
        self.param_frames["Sine"].grid()

    def _on_gen_type_change(self, event=None):
        signal_type = self.gen_type.get()
        for frame in self.param_frames.values():
            frame.grid_remove()
        if signal_type in self.param_frames:
            self.param_frames[signal_type].grid()

    def _build_ma_tab(self, parent):
        frame = ttk.LabelFrame(parent, text="Moving Average")
        frame.pack(fill=tk.BOTH, expand=True, padx=5, pady=5)
        ttk.Label(frame, text="Window Size:").grid(row=0, column=0, padx=5, pady=10, sticky=tk.W)
        self.ma_window = tk.Spinbox(frame, from_=1, to=100, increment=1)
        self.ma_window.delete(0, tk.END)
        self.ma_window.insert(0, "3")
        self.ma_window.grid(row=0, column=1, padx=5, pady=10, sticky=tk.EW)
        ttk.Label(frame, text="(Odd values give centered average)").grid(row=1, column=0, columnspan=2, padx=5, sticky=tk.W)
        ttk.Button(frame, text="Apply Moving Average", command=self.apply_moving_average).grid(row=2, column=0, columnspan=2, padx=5, pady=10, sticky=tk.EW)
        frame.columnconfigure(1, weight=1)

    def _build_deriv_tab(self, parent):
        frame = ttk.LabelFrame(parent, text="Derivatives (Sharpening)")
        frame.pack(fill=tk.BOTH, expand=True, padx=5, pady=5)
        ttk.Button(frame, text="First Derivative\n(y[n] = x[n] - x[n-1])", command=self.apply_first_derivative).pack(fill=tk.X, padx=5, pady=5)
        ttk.Button(frame, text="Second Derivative\n(y[n] = x[n+1] - 2x[n] + x[n-1])", command=self.apply_second_derivative).pack(fill=tk.X, padx=5, pady=5)
        ttk.Label(frame, text="Note: Output length reduces by 1 (1st deriv) or 2 (2nd deriv)", foreground="gray", wraplength=300).pack(padx=5, pady=10)

    def _build_conv_tab(self, parent):
        frame = ttk.LabelFrame(parent, text="Convolution")
        frame.pack(fill=tk.BOTH, expand=True, padx=5, pady=5)
        ttk.Label(frame, text="Convolves Signal 1 with Signal 2").pack(padx=5, pady=5)
        ttk.Label(frame, text="y[n] = Σ x[k] * h[n-k]", font=("TkDefaultFont", 9, "italic")).pack(padx=5)
        ttk.Button(frame, text="Convolve Signals", command=self.apply_convolution).pack(fill=tk.X, padx=5, pady=10)

    def _build_ft_tab(self, parent):
        frame = ttk.LabelFrame(parent, text="Fourier Transform (DFT / IDFT)")
        frame.pack(fill=tk.BOTH, expand=True, padx=5, pady=5)

        # Sampling frequency
        fs_frame = ttk.LabelFrame(frame, text="Sampling Frequency")
        fs_frame.pack(fill=tk.X, padx=5, pady=5)
        ttk.Label(fs_frame, text="Sampling Frequency (Hz):").grid(row=0, column=0, padx=5, pady=5, sticky=tk.W)
        self.ft_sampling_freq = tk.Spinbox(fs_frame, from_=1, to=10000, increment=1)
        self.ft_sampling_freq.delete(0, tk.END)
        self.ft_sampling_freq.insert(0, "1000")
        self.ft_sampling_freq.grid(row=0, column=1, padx=5, pady=5, sticky=tk.EW)
        ttk.Label(fs_frame, text="(Enter the sampling rate of your signal)").grid(row=1, column=0, columnspan=2, padx=5, sticky=tk.W)
        fs_frame.columnconfigure(1, weight=1)

        # DFT
        dft_frame = ttk.LabelFrame(frame, text="Forward Transform (DFT)")
        dft_frame.pack(fill=tk.X, padx=5, pady=5)
        ttk.Label(dft_frame, text="Compute DFT of Signal 1 → Frequency Domain").pack(padx=5, pady=2)
        ttk.Button(dft_frame, text="Apply DFT", command=self.apply_dft).pack(fill=tk.X, padx=5, pady=5)

        # IDFT
        idft_frame = ttk.LabelFrame(frame, text="Inverse Transform (IDFT)")
        idft_frame.pack(fill=tk.X, padx=5, pady=5)
        ttk.Label(idft_frame, text="Reconstruct Signal from Frequency Domain (uses last DFT result)").pack(padx=5, pady=2)
        ttk.Button(idft_frame, text="Apply IDFT (Reconstruct)", command=self.apply_idft).pack(fill=tk.X, padx=5, pady=5)

        # View selection
        plot_frame = ttk.LabelFrame(frame, text="Frequency Domain View")
        plot_frame.pack(fill=tk.X, padx=5, pady=5)

        self.ft_view_var = tk.StringVar(value="amplitude")
        ft_views = [
            ("Frequency vs Amplitude", "amplitude"),
            ("Frequency vs Phase", "phase"),
            ("Both (Subplots)", "both"),
            ("Time Domain (Reconstructed)", "time"),
        ]
        for text, val in ft_views:
            ttk.Radiobutton(plot_frame, text=text, variable=self.ft_view_var, value=val, command=self.update_plot).pack(anchor=tk.W, padx=5)

    def _build_other_tab(self, parent):
        frame = ttk.LabelFrame(parent, text="Other Operations")
        frame.pack(fill=tk.BOTH, expand=True, padx=5, pady=5)

        ops = [
            ("Add Signals", self.apply_add),
            ("Subtract (S1 - S2)", self.apply_subtract),
            ("Multiply by Constant", self.apply_multiply),
            ("Shift Signal", self.apply_shift),
            ("Fold Signal (Reverse)", self.apply_fold),
        ]
        for name, cmd in ops:
            ttk.Button(frame, text=name, command=cmd).pack(fill=tk.X, padx=5, pady=3)

        # View selection for time domain
        plot_frame = ttk.LabelFrame(parent, text="Time Domain View")
        plot_frame.pack(fill=tk.X, padx=5, pady=10)

        self.view_var = tk.StringVar(value="signal1")
        views = [
            ("Signal 1", "signal1"),
            ("Signal 2", "signal2"),
            ("Two Signals Only", "two_signals"),
            ("Result", "result"),
            ("Convolution View", "conv"),
            ("Original + Result", "compare_single"),
            ("S1 + S2 + Result", "compare_double"),
            ("Overlay All", "overlay"),
        ]
        for text, val in views:
            ttk.Radiobutton(plot_frame, text=text, variable=self.view_var, value=val, command=self.update_plot).pack(anchor=tk.W, padx=5)

    def _build_plot_panel(self, parent):
        self.fig = Figure(figsize=(8, 6), dpi=100)
        self.ax = self.fig.add_subplot(111)
        self._configure_axes(self.ax, "Index (n)", "Amplitude", "Signal Plot")

        self.canvas = FigureCanvasTkAgg(self.fig, master=parent)
        self.canvas.get_tk_widget().pack(fill=tk.BOTH, expand=True)

        toolbar_frame = ttk.Frame(parent)
        toolbar_frame.pack(fill=tk.X)
        toolbar = NavigationToolbar2Tk(self.canvas, toolbar_frame)
        toolbar.update()

    def _build_status_bar(self):
        self.status_var = tk.StringVar(value="Ready")
        ttk.Label(self.root, textvariable=self.status_var, relief=tk.SUNKEN, anchor=tk.W).pack(fill=tk.X, side=tk.BOTTOM, padx=5, pady=5)

    # ============================================================
    # PLOTTING HELPERS
    # ============================================================
    def _configure_axes(self, ax, xlabel, ylabel, title):
        ax.clear()
        ax.set_xlabel(xlabel)
        ax.set_ylabel(ylabel)
        ax.set_title(title)
        ax.grid(True, alpha=0.3)

    def _plot_signal(self, ax, signal, label, color='b', alpha=1.0, linewidth=1, markersize=4):
        indices, samples = signal
        ax.plot(indices, samples, f'{color}-', label=label, alpha=alpha, linewidth=linewidth)
        ax.plot(indices, samples, f'{color}o', alpha=alpha, markersize=markersize)

    def _finish_plot(self):
        self.ax.legend()
        self.fig.tight_layout()
        self.canvas.draw()

    # ============================================================
    # MAIN PLOT UPDATE
    # ============================================================
    def update_plot(self):
        """Update the plot based on current view mode."""
        # Determine which view system to use
        ft_view = self.ft_view_var.get() if hasattr(self, 'ft_view_var') else None

        # Fourier domain views take priority when freq_data exists
        if self.freq_data is not None and ft_view in ("amplitude", "phase", "both", "time"):
            self._plot_fourier_domain(ft_view)
        else:
            # Time domain views
            view = self.view_var.get()
            self._plot_time_domain(view)

    def _plot_time_domain(self, view):
        self._configure_axes(self.ax, "Index (n)", "Amplitude", f"Signal Plot - {view.replace('_', ' ').title()}")

        if view == "signal1" and self.signal1 is not None:
            self._plot_signal(self.ax, self.signal1, "Signal 1", 'b')
        elif view == "signal2" and self.signal2 is not None:
            self._plot_signal(self.ax, self.signal2, "Signal 2", 'g')
        elif view == "two_signals":
            if self.signal1 is not None:
                self._plot_signal(self.ax, self.signal1, "Signal 1", 'b', alpha=0.7)
            if self.signal2 is not None:
                self._plot_signal(self.ax, self.signal2, "Signal 2", 'g', alpha=0.7)
        elif view == "result" and self.result_signal is not None:
            self._plot_signal(self.ax, self.result_signal, "Result", 'r')
        elif view == "conv":
            if self.signal1 is not None:
                self._plot_signal(self.ax, self.signal1, "Signal 1 (Input)", 'b', alpha=0.7)
            if self.result_signal is not None:
                self._plot_signal(self.ax, self.result_signal, "Convolution Result", 'r')
        elif view == "compare_single":
            if self.signal1 is not None:
                self._plot_signal(self.ax, self.signal1, "Original", 'b', alpha=0.7)
            if self.result_signal is not None:
                self._plot_signal(self.ax, self.result_signal, "Result", 'r')
        elif view == "compare_double":
            if self.signal1 is not None:
                self._plot_signal(self.ax, self.signal1, "Signal 1", 'b', alpha=0.7)
            if self.signal2 is not None:
                self._plot_signal(self.ax, self.signal2, "Signal 2", 'g', alpha=0.7)
            if self.result_signal is not None:
                self._plot_signal(self.ax, self.result_signal, "Result", 'r')
        elif view == "overlay":
            if self.signal1 is not None:
                self._plot_signal(self.ax, self.signal1, "Signal 1", 'b', alpha=0.7)
            if self.signal2 is not None:
                self._plot_signal(self.ax, self.signal2, "Signal 2", 'g', alpha=0.7)
            if self.result_signal is not None:
                self._plot_signal(self.ax, self.result_signal, "Result", 'r', alpha=0.7)

        self._finish_plot()

    def _plot_fourier_domain(self, view):
        frequencies, amplitudes, phases = self.freq_data

        if view == "amplitude":
            self._configure_axes(self.ax, "Frequency (Hz)", "Amplitude", "Frequency vs Amplitude (DFT)")
            self._plot_signal(self.ax, (frequencies, amplitudes), "Amplitude Spectrum", 'b')
        elif view == "phase":
            self._configure_axes(self.ax, "Frequency (Hz)", "Phase (radians)", "Frequency vs Phase (DFT)")
            self._plot_signal(self.ax, (frequencies, phases), "Phase Spectrum", 'g')
        elif view == "both":
            # Create subplots
            self.fig.clear()
            ax1 = self.fig.add_subplot(211)
            ax2 = self.fig.add_subplot(212)
            self.ax = ax1  # Keep reference for potential future use

            self._plot_signal(ax1, (frequencies, amplitudes), "Amplitude", 'b')
            ax1.set_ylabel("Amplitude")
            ax1.grid(True, alpha=0.3)
            ax1.set_title("Frequency vs Amplitude (DFT)")
            ax1.legend()

            self._plot_signal(ax2, (frequencies, phases), "Phase", 'g')
            ax2.set_xlabel("Frequency (Hz)")
            ax2.set_ylabel("Phase (radians)")
            ax2.grid(True, alpha=0.3)
            ax2.set_title("Frequency vs Phase (DFT)")
            ax2.legend()

            self.fig.tight_layout()
            self.canvas.draw()
            return
        elif view == "time":
            if self.result_signal is not None:
                self._configure_axes(self.ax, "Index (n)", "Amplitude", "Reconstructed Time Domain Signal (IDFT)")
                self._plot_signal(self.ax, self.result_signal, "Reconstructed Signal", 'r')
            else:
                self._configure_axes(self.ax, "Index (n)", "Amplitude", "No reconstructed signal - Apply IDFT first")

        self._finish_plot()

    # ============================================================
    # SIGNAL LOADING / GENERATION
    # ============================================================
    def load_signal1(self):
        filepath = filedialog.askopenfilename(title="Load Signal 1", filetypes=[("Text files", "*.txt"), ("All files", "*.*")])
        if filepath:
            try:
                self.signal1 = ReadSignalFile(filepath)
                self.s1_info_label.config(text=f"Loaded: {len(self.signal1[1])} samples", foreground="green")
                self._update_status(f"Loaded Signal 1 from {filepath}")
                self.view_var.set("signal1")
                self.update_plot()
                self._update_results_text(self._format_signal_info(self.signal1, "Signal 1"))
            except Exception as e:
                messagebox.showerror("Error", f"Failed to load signal: {e}")

    def load_signal2(self):
        filepath = filedialog.askopenfilename(title="Load Signal 2", filetypes=[("Text files", "*.txt"), ("All files", "*.*")])
        if filepath:
            try:
                self.signal2 = ReadSignalFile(filepath)
                self.s2_info_label.config(text=f"Loaded: {len(self.signal2[1])} samples", foreground="green")
                self._update_status(f"Loaded Signal 2 from {filepath}")
                self.view_var.set("two_signals")
                self.update_plot()
                info = self._format_signal_info(self.signal1, "Signal 1") + "\n" + self._format_signal_info(self.signal2, "Signal 2")
                self._update_results_text(info)
            except Exception as e:
                messagebox.showerror("Error", f"Failed to load signal: {e}")

    def generate_signal(self, which):
        try:
            length = int(self.gen_length.get())
            signal_type = self.gen_type.get()
            indices = list(range(length))
            samples = []

            if signal_type == "Sine":
                freq = float(self.gen_freq.get())
                phase = float(self.gen_phase.get())
                samples = [np.sin(2 * np.pi * freq * i / length + phase) for i in range(length)]
            elif signal_type == "Cosine":
                freq = float(self.gen_freq.get())
                phase = float(self.gen_phase.get())
                samples = [np.cos(2 * np.pi * freq * i / length + phase) for i in range(length)]
            elif signal_type == "Step":
                pos = float(self.gen_step_pos.get())
                threshold = int(pos * length)
                samples = [1.0 if i >= threshold else 0.0 for i in range(length)]
            elif signal_type == "Ramp":
                start = float(self.gen_ramp_start.get())
                end = float(self.gen_ramp_end.get())
                samples = [start + (end - start) * i / (length - 1) for i in range(length)]
            elif signal_type == "Impulse":
                pos = float(self.gen_impulse_pos.get())
                impulse_idx = int(pos * (length - 1))
                samples = [1.0 if i == impulse_idx else 0.0 for i in range(length)]
            elif signal_type == "Noise":
                std = float(self.gen_noise_std.get())
                np.random.seed(42)
                samples = list(np.random.normal(0, std, length))

            signal = (indices, samples)

            if which == 1:
                self.signal1 = signal
                self.s1_info_label.config(text=f"Generated: {length} samples", foreground="green")
            else:
                self.signal2 = signal
                self.s2_info_label.config(text=f"Generated: {length} samples", foreground="green")

            self._update_status(f"Generated {signal_type} signal ({length} samples)")
            # IMPORTANT: Set view to show the newly generated signal
            if which == 1:
                self.view_var.set("signal1")
            else:
                self.view_var.set("signal2")
            self.update_plot()
            self._update_results_text(self._format_signal_info(signal, f"Signal {which}"))
        except Exception as e:
            messagebox.showerror("Error", f"Failed to generate signal: {e}")

    # ============================================================
    # OPERATION HANDLERS
    # ============================================================
    def _apply_operation(self, name, func, *args, view_mode=None, **kwargs):
        """Generic operation handler."""
        try:
            self.result_signal = func(*args, **kwargs)
            self._update_status(f"{name} applied")
            if view_mode:
                self.view_var.set(view_mode)
            self.update_plot()
            info = self._format_signal_info(self.signal1, "Input") + "\n" + self._format_signal_info(self.result_signal, name)
            self._update_results_text(info)
        except Exception as e:
            messagebox.showerror("Error", f"{name} failed: {e}")

    def apply_moving_average(self):
        if self.signal1 is None:
            messagebox.showwarning("Warning", "Load Signal 1 first")
            return
        window = int(self.ma_window.get())
        self._apply_operation("Moving Average", MovingAverage, self.signal1, window, view_mode="compare_single")

    def apply_first_derivative(self):
        if self.signal1 is None:
            messagebox.showwarning("Warning", "Load Signal 1 first")
            return
        self._apply_operation("First Derivative", FirstDerivative, self.signal1, view_mode="compare_single")

    def apply_second_derivative(self):
        if self.signal1 is None:
            messagebox.showwarning("Warning", "Load Signal 1 first")
            return
        self._apply_operation("Second Derivative", SecondDerivative, self.signal1, view_mode="compare_single")

    def apply_convolution(self):
        if self.signal1 is None or self.signal2 is None:
            messagebox.showwarning("Warning", "Load both Signal 1 and Signal 2")
            return
        try:
            self.result_signal = Convolve(self.signal1, self.signal2)
            self._update_status("Convolution applied")
            self.view_var.set("conv")
            self.update_plot()
            info = (self._format_signal_info(self.signal1, "Signal 1") + "\n" +
                    self._format_signal_info(self.signal2, "Signal 2") + "\n" +
                    self._format_signal_info(self.result_signal, "Convolution Result"))
            self._update_results_text(info)
        except Exception as e:
            messagebox.showerror("Error", f"Convolution failed: {e}")

    def apply_dft(self):
        if self.signal1 is None:
            messagebox.showwarning("Warning", "Load Signal 1 first")
            return
        try:
            fs = float(self.ft_sampling_freq.get())
            if fs <= 0:
                messagebox.showerror("Error", "Sampling frequency must be positive")
                return

            frequencies, amplitudes, phases = DFT(self.signal1, fs)
            self.freq_data = (frequencies, amplitudes, phases)

            self._update_status(f"DFT applied (fs={fs} Hz, N={len(self.signal1[1])})")
            self.ft_view_var.set("amplitude")
            self.update_plot()

            result_text = f"DFT Result (fs={fs} Hz, N={len(self.signal1[1])}):\n"
            result_text += f"  Frequency range: [{min(frequencies):.2f}, {max(frequencies):.2f}] Hz\n"
            result_text += f"  Amplitude range: [{min(amplitudes):.3f}, {max(amplitudes):.3f}]\n"
            result_text += f"  Phase range: [{min(phases):.3f}, {max(phases):.3f}] rad\n\n"
            result_text += "First 10 frequency bins:\n"
            for i in range(min(10, len(frequencies))):
                result_text += f"  k={i}: f={frequencies[i]:.2f} Hz, A={amplitudes[i]:.4f}, φ={phases[i]:.4f} rad\n"
            if len(frequencies) > 10:
                result_text += f"  ... ({len(frequencies)-10} more bins)\n"

            self._update_results_text(result_text)
        except Exception as e:
            messagebox.showerror("Error", f"DFT failed: {e}")

    def apply_idft(self):
        if self.freq_data is None:
            messagebox.showwarning("Warning", "No frequency domain data available. Apply DFT first.")
            return
        try:
            frequencies, amplitudes, phases = self.freq_data
            fs = float(self.ft_sampling_freq.get())

            indices, samples = IDFT(amplitudes, phases, fs)
            self.result_signal = (indices, samples)

            self._update_status(f"IDFT applied (reconstructed {len(samples)} samples)")
            self.ft_view_var.set("time")
            self.update_plot()

            result_text = f"IDFT Reconstruction Result:\n"
            result_text += f"  Reconstructed samples: {len(samples)}\n"
            result_text += f"  Index range: [{indices[0]}, {indices[-1]}]\n"
            result_text += f"  Sample range: [{min(samples):.3f}, {max(samples):.3f}]\n"
            result_text += f"  Mean: {np.mean(samples):.3f}\n\n"
            result_text += "First 10 reconstructed samples:\n"
            for i in range(min(10, len(samples))):
                result_text += f"  n={indices[i]}: {samples[i]:.6f}\n"
            if len(samples) > 10:
                result_text += f"  ... ({len(samples)-10} more samples)\n"

            self._update_results_text(result_text)
        except Exception as e:
            messagebox.showerror("Error", f"IDFT failed: {e}")

    def apply_add(self):
        if self.signal1 is None or self.signal2 is None:
            messagebox.showwarning("Warning", "Load both signals")
            return
        self._apply_operation("Add", AddSignals, [self.signal1, self.signal2], view_mode="compare_double")

    def apply_subtract(self):
        if self.signal1 is None or self.signal2 is None:
            messagebox.showwarning("Warning", "Load both signals")
            return
        self._apply_operation("Subtract", SubtractSignals, self.signal1, self.signal2, view_mode="compare_double")

    def apply_multiply(self):
        if self.signal1 is None:
            messagebox.showwarning("Warning", "Load Signal 1 first")
            return
        const = simpledialog.askfloat("Multiply", "Enter constant:", initialvalue=2.0)
        if const is not None:
            self._apply_operation(f"Multiply by {const}", MultiplySignal, self.signal1, const, view_mode="compare_single")

    def apply_shift(self):
        if self.signal1 is None:
            messagebox.showwarning("Warning", "Load Signal 1 first")
            return
        k = simpledialog.askinteger("Shift", "Enter shift amount (k):", initialvalue=1)
        if k is not None:
            self._apply_operation(f"Shift by {k}", ShiftSignal, self.signal1, k, view_mode="compare_single")

    def apply_fold(self):
        if self.signal1 is None:
            messagebox.showwarning("Warning", "Load Signal 1 first")
            return
        self._apply_operation("Fold", FoldSignal, self.signal1, view_mode="compare_single")

    def save_result(self):
        if self.result_signal is None:
            messagebox.showwarning("Warning", "No result to save")
            return
        filepath = filedialog.asksaveasfilename(title="Save Result", defaultextension=".txt", filetypes=[("Text files", "*.txt"), ("All files", "*.*")])
        if filepath:
            try:
                indices, samples = self.result_signal
                with open(filepath, "w") as f:
                    f.write(f"{len(samples)}\n")
                    for idx, samp in zip(indices, samples):
                        f.write(f"{idx} {samp}\n")
                self._update_status(f"Result saved to {filepath}")
                messagebox.showinfo("Success", "Result saved successfully")
            except Exception as e:
                messagebox.showerror("Error", f"Save failed: {e}")

    # ============================================================
    # UTILITIES
    # ============================================================
    def _update_status(self, msg):
        self.status_var.set(msg)
        self.root.update_idletasks()

    def _update_results_text(self, text):
        self.results_text.delete(1.0, tk.END)
        self.results_text.insert(tk.END, text)

    def _format_signal_info(self, signal, name="Signal"):
        if signal is None:
            return f"{name}: None\n"
        indices, samples = signal
        return (f"{name}:\n"
                f"  Length: {len(samples)}\n"
                f"  Index range: [{indices[0]}, {indices[-1]}]\n"
                f"  Sample range: [{min(samples):.3f}, {max(samples):.3f}]\n"
                f"  Mean: {np.mean(samples):.3f}\n")

    def _setup_plot(self):
        self.update_plot()


def main():
    root = tk.Tk()
    app = SignalProcessingGUI(root)
    root.mainloop()


if __name__ == "__main__":
    main()