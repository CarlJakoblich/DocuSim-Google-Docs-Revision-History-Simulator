"""Simple GUI wrapper for DocuSim.

This keeps the original typing logic in docusim.py and provides a small
Tkinter front-end to collect text, then run the simulation on a background
thread. Defaults match the CLI defaults in docusim.main().
"""

import threading
import tkinter as tk
from tkinter import messagebox
from tkinter import scrolledtext
import sys
import io

import pynput

from docusim import (
    ensure_nltk_data,
    load_word_frequencies,
    falsify_google_docs_history,
)


# Default parameters taken from docusim.main()
DEFAULT_PARAMS = dict(
    min_interval=1.5,
    max_interval=6,
    min_break=30,
    max_break=75,
    min_sentences=2,
    max_sentences=5,
    long_break_prob=0.07,
    long_break_min=90,
    long_break_max=300,
    burst_prob=0.4,
    burst_length_min=2,
    burst_length_max=4,
    typo_prob=0.02,
    capitalization_error_prob=0.03,
    typing_speed_factor=2,
)

# Parameter metadata: label and caster
PARAM_FIELDS = [
    ("min_interval", "Min sentence interval (s)", float),
    ("max_interval", "Max sentence interval (s)", float),
    ("min_break", "Min short break (s)", int),
    ("max_break", "Max short break (s)", int),
    ("min_sentences", "Min sentences/session", int),
    ("max_sentences", "Max sentences/session", int),
    ("long_break_prob", "Long break probability (0-1)", float),
    ("long_break_min", "Min long break (s)", int),
    ("long_break_max", "Max long break (s)", int),
    ("burst_prob", "Burst probability (0-1)", float),
    ("burst_length_min", "Min burst length (words)", int),
    ("burst_length_max", "Max burst length (words)", int),
    ("typo_prob", "Typo probability per char (0-1)", float),
    ("capitalization_error_prob", "Capitalization error prob (0-1)", float),
    ("typing_speed_factor", "Typing speed factor (>0)", float),
]


class TkTextRedirect(io.TextIOBase):
    """File-like object that appends to a Tk text widget from any thread."""

    def __init__(self, widget: scrolledtext.ScrolledText):
        super().__init__()
        self.widget = widget

    def write(self, s: str) -> int:  # noqa: D401
        if not s:
            return 0
        # Schedule append on the main thread
        self.widget.after(0, self._append, s)
        return len(s)

    def flush(self) -> None:  # pragma: no cover - nothing to flush
        return

    def _append(self, s: str) -> None:
        self.widget.configure(state=tk.NORMAL)
        self.widget.insert(tk.END, s)
        self.widget.see(tk.END)
        self.widget.configure(state=tk.DISABLED)


class DocuSimGUI:
    def __init__(self, root: tk.Tk) -> None:
        self.root = root
        self.root.title("DocuSim GUI")

        # Text input
        tk.Label(root, text="Paste the text to simulate (Ctrl/Cmd+V)." ).pack(anchor="w", padx=10, pady=(10, 0))
        self.text_box = scrolledtext.ScrolledText(root, width=90, height=12, wrap=tk.WORD)
        self.text_box.pack(padx=10, pady=(0, 10))

        # Parameter inputs
        params_frame = tk.LabelFrame(root, text="Parameters")
        params_frame.pack(fill="x", padx=10, pady=(0, 10))
        self.param_entries = {}
        for idx, (key, label, _caster) in enumerate(PARAM_FIELDS):
            row = idx // 3
            col = idx % 3
            container = tk.Frame(params_frame)
            container.grid(row=row, column=col, padx=6, pady=4, sticky="w")
            tk.Label(container, text=label).pack(anchor="w")
            entry = tk.Entry(container, width=12)
            entry.insert(0, str(DEFAULT_PARAMS[key]))
            entry.pack(anchor="w")
            self.param_entries[key] = entry

        # Buttons
        btn_frame = tk.Frame(root)
        btn_frame.pack(fill="x", padx=10)
        self.start_btn = tk.Button(btn_frame, text="Start Typing", command=self.start_simulation)
        self.start_btn.pack(side="left")

        self.status_var = tk.StringVar(value="Idle. Paste text, adjust params, click Start, then switch to your doc when prompted.")
        tk.Label(root, textvariable=self.status_var, anchor="w", fg="blue").pack(fill="x", padx=10, pady=(8, 4))

        # Log output
        tk.Label(root, text="Log (captures script output)").pack(anchor="w", padx=10)
        self.log_box = scrolledtext.ScrolledText(root, width=90, height=12, wrap=tk.WORD, state=tk.DISABLED)
        self.log_box.pack(padx=10, pady=(0, 10))
        self.stdout_redirect = TkTextRedirect(self.log_box)

    # Thread-safe status updates
    def _set_status(self, msg: str) -> None:
        self.root.after(0, lambda: self.status_var.set(msg))

    def _toggle_controls(self, enabled: bool) -> None:
        state = tk.NORMAL if enabled else tk.DISABLED
        self.root.after(0, lambda: self.start_btn.config(state=state))

    def start_simulation(self) -> None:
        text = self.text_box.get("1.0", tk.END).strip()
        if not text:
            messagebox.showwarning("DocuSim", "Please paste some text first.")
            return

        try:
            params = self._collect_params()
        except ValueError as exc:
            messagebox.showerror("DocuSim", f"Parameter error: {exc}")
            return

        # Run heavy work off the UI thread
        worker = threading.Thread(target=self._run_simulation, args=(text, params), daemon=True)
        worker.start()

    def _collect_params(self) -> dict:
        params: dict = {}
        for key, _label, caster in PARAM_FIELDS:
            raw = self.param_entries[key].get().strip()
            if raw == "":
                params[key] = DEFAULT_PARAMS[key]
                continue
            try:
                params[key] = caster(raw)
            except Exception as exc:  # noqa: BLE001 broad for user input
                raise ValueError(f"{key} invalid: {exc}") from exc

        # Basic validations mirroring CLI logic
        if params["min_interval"] < 0 or params["max_interval"] < params["min_interval"]:
            raise ValueError("Interval must be non-negative and max >= min")
        if params["min_break"] < 0 or params["max_break"] < params["min_break"]:
            raise ValueError("Break durations invalid")
        if params["min_sentences"] <= 0 or params["max_sentences"] < params["min_sentences"]:
            raise ValueError("Sentences/session invalid")
        if params["long_break_min"] < 0 or params["long_break_max"] < params["long_break_min"]:
            raise ValueError("Long break durations invalid")
        if params["burst_length_min"] < 1 or params["burst_length_max"] < params["burst_length_min"]:
            raise ValueError("Burst length invalid (min 1)")
        if params["typing_speed_factor"] <= 0:
            raise ValueError("Typing speed factor must be positive")
        for prob_key in ("long_break_prob", "burst_prob", "typo_prob", "capitalization_error_prob"):
            if not 0 <= params[prob_key] <= 1:
                raise ValueError(f"{prob_key} must be between 0 and 1")

        return params

    def _run_simulation(self, text: str, params: dict) -> None:
        self._toggle_controls(False)
        try:
            self._log("=== DocuSim run started ===\n")
            self._set_status("Checking NLTK data (downloads on first run)...")
            ensure_nltk_data()

            self._set_status("Loading word frequencies...")
            word_freq = load_word_frequencies()
            if not word_freq:
                raise RuntimeError("Failed to load word frequencies.")

            self._set_status("Ready. After clicking OK, you get 5 seconds to switch to Google Docs.")
            messagebox.showinfo("DocuSim", "Switch to your target document within 5 seconds after you press OK.")

            keyboard = pynput.keyboard.Controller()

            # Redirect stdout/stderr so prints from docusim land in the log box
            with self._redirect_console():
                falsify_google_docs_history(text=text, word_freq=word_freq, keyboard_override=keyboard, **params)

            self._set_status("Typing complete. You can run another simulation.")
            self._log("\n=== DocuSim run finished ===\n")
        except Exception as exc:  # noqa: BLE001 broad for GUI surfacing
            self._set_status("Error: see dialog.")
            messagebox.showerror("DocuSim", f"An error occurred:\n{exc}")
        finally:
            self._toggle_controls(True)

    def _redirect_console(self):
        """Context manager to redirect stdout/stderr to the log widget."""
        gui = self

        class RedirectCtx:
            def __enter__(self_inner):
                self_inner.prev_out, self_inner.prev_err = sys.stdout, sys.stderr
                sys.stdout = gui.stdout_redirect
                sys.stderr = gui.stdout_redirect
                return self_inner

            def __exit__(self_inner, exc_type, exc_val, exc_tb):
                sys.stdout, sys.stderr = self_inner.prev_out, self_inner.prev_err

        return RedirectCtx()

    def _log(self, msg: str) -> None:
        self.stdout_redirect.write(msg)


def main() -> None:
    root = tk.Tk()
    DocuSimGUI(root)
    root.mainloop()


if __name__ == "__main__":
    main()
