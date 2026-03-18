"""
Personal Knowledge Digitiser — GUI
====================================
Modern dark-themed desktop interface built with customtkinter.
Wraps the core digitiser module for drag-and-drop-style OCR processing.

Usage:
  python gui.py
  (or double-click launch.bat)
"""

import json
import os
import threading
import tkinter as tk
from datetime import datetime
from pathlib import Path
from tkinter import filedialog, messagebox

import customtkinter as ctk
from PIL import Image, ImageTk

# Import our core OCR engine.
from digitiser import (
    ConfigError,
    ValidationError,
    analyse_image,
    collect_images,
    load_config,
    save_result,
    REQUEST_DELAY_SECONDS,
)
import time

from azure.ai.vision.imageanalysis import ImageAnalysisClient
from azure.core.credentials import AzureKeyCredential
from azure.core.exceptions import HttpResponseError

# ---------------------------------------------------------------------------
# Theme & appearance
# ---------------------------------------------------------------------------

ctk.set_appearance_mode("dark")
ctk.set_default_color_theme("blue")

ACCENT = "#3B82F6"        # Blue-500
ACCENT_HOVER = "#2563EB"  # Blue-600
SUCCESS = "#22C55E"       # Green-500
WARNING = "#F59E0B"       # Amber-500
ERROR = "#EF4444"         # Red-500
SURFACE = "#1E1E2E"       # Card background
BG_DARK = "#11111B"       # Main background
TEXT_DIM = "#6C7086"       # Muted text
TEXT_MAIN = "#CDD6F4"      # Primary text
FIELD_BORDER = "#313244"   # Input borders


class StatusTag:
    """Colour constants for the log panel."""
    INFO = TEXT_MAIN
    SUCCESS = SUCCESS
    WARNING = WARNING
    ERROR = ERROR
    ACCENT = ACCENT


# ---------------------------------------------------------------------------
# Credentials dialog (modal)
# ---------------------------------------------------------------------------

class CredentialsDialog(ctk.CTkToplevel):
    """Modal dialog for entering / editing Azure Vision credentials."""

    def __init__(self, parent, endpoint: str = "", key: str = ""):
        super().__init__(parent)

        self.title("Azure Credentials")
        self.geometry("520x380")
        self.minsize(460, 340)
        self.configure(fg_color=BG_DARK)
        self.resizable(False, False)
        self.transient(parent)
        self.grab_set()

        # Result — set by _on_connect before closing.
        self.result: tuple[str, str] | None = None

        # ---- Card container ----
        card = ctk.CTkFrame(self, fg_color=SURFACE, corner_radius=14)
        card.pack(fill="both", expand=True, padx=24, pady=24)

        # Title
        ctk.CTkLabel(
            card, text="Connect to Azure Vision",
            font=ctk.CTkFont(family="Segoe UI", size=18, weight="bold"),
            text_color=TEXT_MAIN,
        ).pack(anchor="w", padx=24, pady=(24, 4))

        ctk.CTkLabel(
            card,
            text="Enter your Azure Computer Vision resource credentials.\nThese are saved locally in .env and never transmitted elsewhere.",
            font=ctk.CTkFont(size=12), text_color=TEXT_DIM,
            justify="left",
        ).pack(anchor="w", padx=24, pady=(0, 16))

        # ---- Endpoint ----
        ctk.CTkLabel(
            card, text="ENDPOINT",
            font=ctk.CTkFont(size=11, weight="bold"), text_color=TEXT_DIM,
        ).pack(anchor="w", padx=24, pady=(0, 4))

        self._endpoint_entry = ctk.CTkEntry(
            card,
            placeholder_text="https://your-resource.cognitiveservices.azure.com/",
            font=ctk.CTkFont(size=13), fg_color=BG_DARK,
            border_color=FIELD_BORDER, corner_radius=8, height=40,
        )
        self._endpoint_entry.pack(fill="x", padx=24, pady=(0, 12))
        if endpoint:
            self._endpoint_entry.insert(0, endpoint)

        # ---- Key ----
        ctk.CTkLabel(
            card, text="API KEY",
            font=ctk.CTkFont(size=11, weight="bold"), text_color=TEXT_DIM,
        ).pack(anchor="w", padx=24, pady=(0, 4))

        self._key_entry = ctk.CTkEntry(
            card,
            placeholder_text="Paste your API key here",
            font=ctk.CTkFont(size=13), fg_color=BG_DARK,
            border_color=FIELD_BORDER, corner_radius=8, height=40,
            show="*",
        )
        self._key_entry.pack(fill="x", padx=24, pady=(0, 6))
        if key:
            self._key_entry.insert(0, key)

        # Show / hide toggle
        self._show_key_var = ctk.BooleanVar(value=False)
        self._chk_show = ctk.CTkCheckBox(
            card, text="Show key",
            variable=self._show_key_var,
            command=self._toggle_key_visibility,
            font=ctk.CTkFont(size=11), text_color=TEXT_DIM,
            fg_color=ACCENT, hover_color=ACCENT_HOVER,
            corner_radius=4, height=20, width=20,
            checkbox_width=18, checkbox_height=18,
        )
        self._chk_show.pack(anchor="w", padx=24, pady=(0, 16))

        # ---- Buttons ----
        btn_frame = ctk.CTkFrame(card, fg_color="transparent")
        btn_frame.pack(fill="x", padx=24, pady=(0, 24))

        self._btn_connect = ctk.CTkButton(
            btn_frame, text="Connect", command=self._on_connect,
            fg_color=ACCENT, hover_color=ACCENT_HOVER,
            corner_radius=8, height=40,
            font=ctk.CTkFont(size=14, weight="bold"),
        )
        self._btn_connect.pack(side="right", padx=(8, 0))

        self._btn_cancel = ctk.CTkButton(
            btn_frame, text="Cancel", command=self.destroy,
            fg_color="transparent", border_width=2, border_color=FIELD_BORDER,
            hover_color=FIELD_BORDER, text_color=TEXT_DIM,
            corner_radius=8, height=40,
            font=ctk.CTkFont(size=14),
        )
        self._btn_cancel.pack(side="right")

        # Focus the first empty field.
        if not endpoint:
            self._endpoint_entry.focus_set()
        elif not key:
            self._key_entry.focus_set()

        # Enter key to submit.
        self.bind("<Return>", lambda e: self._on_connect())

    def _toggle_key_visibility(self):
        self._key_entry.configure(show="" if self._show_key_var.get() else "*")

    def _on_connect(self):
        endpoint = self._endpoint_entry.get().strip()
        key = self._key_entry.get().strip()

        if not endpoint:
            self._flash_error(self._endpoint_entry, "Endpoint is required")
            return
        if not key:
            self._flash_error(self._key_entry, "API key is required")
            return

        self.result = (endpoint, key)
        self.destroy()

    def _flash_error(self, entry: ctk.CTkEntry, msg: str):
        """Briefly highlight an entry in red."""
        entry.configure(border_color=ERROR)
        entry.focus_set()
        self.after(1500, lambda: entry.configure(border_color=FIELD_BORDER))


# ---------------------------------------------------------------------------
# Main application window
# ---------------------------------------------------------------------------

class DigitiserApp(ctk.CTk):
    def __init__(self):
        super().__init__()

        self.title("Personal Knowledge Digitiser")
        self.geometry("1100x750")
        self.minsize(900, 600)
        self.configure(fg_color=BG_DARK)

        # State
        self._image_paths: list[Path] = []
        self._output_dir = Path("results").resolve()
        self._client: ImageAnalysisClient | None = None
        self._processing = False
        self._results: list[dict] = []
        self._endpoint = ""
        self._key = ""

        self._build_ui()
        self._try_connect_from_env()

    # ------------------------------------------------------------------
    # UI construction
    # ------------------------------------------------------------------

    def _build_ui(self):
        self._build_header()
        self._content = ctk.CTkFrame(self, fg_color="transparent")
        self._content.pack(fill="both", expand=True, padx=20, pady=(0, 20))
        self._content.columnconfigure(1, weight=1)
        self._content.rowconfigure(0, weight=1)

        self._build_left_panel()
        self._build_right_panel()
        self._build_footer()

    def _build_header(self):
        header = ctk.CTkFrame(self, fg_color=SURFACE, corner_radius=0, height=64)
        header.pack(fill="x")
        header.pack_propagate(False)

        title = ctk.CTkLabel(
            header,
            text="  Personal Knowledge Digitiser",
            font=ctk.CTkFont(family="Segoe UI", size=20, weight="bold"),
            text_color=TEXT_MAIN,
        )
        title.pack(side="left", padx=20)

        # Connection indicator (right side of header)
        self._status_dot = ctk.CTkLabel(
            header, text="", width=12, height=12,
            fg_color=TEXT_DIM, corner_radius=6,
        )
        self._status_dot.pack(side="right", padx=(0, 16))

        self._status_label = ctk.CTkLabel(
            header, text="Not connected",
            font=ctk.CTkFont(size=12), text_color=TEXT_DIM,
        )
        self._status_label.pack(side="right", padx=(0, 6))

        # Gear / credentials button in header
        self._btn_creds_header = ctk.CTkButton(
            header, text="Credentials",
            command=self._open_credentials_dialog,
            fg_color="transparent", border_width=1, border_color=FIELD_BORDER,
            hover_color=FIELD_BORDER, text_color=TEXT_DIM,
            corner_radius=8, height=32, width=110,
            font=ctk.CTkFont(size=12),
        )
        self._btn_creds_header.pack(side="right", padx=(0, 8))

    def _build_left_panel(self):
        left = ctk.CTkFrame(self._content, fg_color=SURFACE, corner_radius=12, width=340)
        left.grid(row=0, column=0, sticky="ns", padx=(0, 12))
        left.grid_propagate(False)
        left.columnconfigure(0, weight=1)

        next_row = 0

        # --- Azure credentials section ---
        section_label(left, "Azure Connection", row=next_row); next_row += 1

        # Credential status card
        self._cred_card = ctk.CTkFrame(left, fg_color=BG_DARK, corner_radius=8, height=70)
        self._cred_card.grid(row=next_row, column=0, padx=16, pady=(0, 6), sticky="ew"); next_row += 1
        self._cred_card.grid_propagate(False)
        self._cred_card.columnconfigure(1, weight=1)

        self._cred_status_dot = ctk.CTkLabel(
            self._cred_card, text="", width=10, height=10,
            fg_color=TEXT_DIM, corner_radius=5,
        )
        self._cred_status_dot.grid(row=0, column=0, padx=(12, 8), pady=(12, 0))

        self._cred_status_text = ctk.CTkLabel(
            self._cred_card, text="No credentials configured",
            font=ctk.CTkFont(size=12, weight="bold"), text_color=TEXT_DIM,
            anchor="w",
        )
        self._cred_status_text.grid(row=0, column=1, pady=(12, 0), sticky="w")

        self._cred_endpoint_preview = ctk.CTkLabel(
            self._cred_card, text="",
            font=ctk.CTkFont(size=11), text_color=TEXT_DIM,
            anchor="w",
        )
        self._cred_endpoint_preview.grid(row=1, column=0, columnspan=2, padx=12, pady=(2, 8), sticky="w")

        # Connect / Edit button
        self._btn_credentials = ctk.CTkButton(
            left, text="Connect to Azure",
            command=self._open_credentials_dialog,
            fg_color=ACCENT, hover_color=ACCENT_HOVER,
            corner_radius=8, height=38,
            font=ctk.CTkFont(size=13, weight="bold"),
        )
        self._btn_credentials.grid(row=next_row, column=0, padx=16, pady=(0, 4), sticky="ew"); next_row += 1

        self._btn_disconnect = ctk.CTkButton(
            left, text="Disconnect",
            command=self._disconnect,
            fg_color="transparent", hover_color="#313244",
            text_color=TEXT_DIM, height=28,
            font=ctk.CTkFont(size=11),
            corner_radius=6,
        )
        self._btn_disconnect.grid(row=next_row, column=0, padx=16, pady=(0, 12), sticky="ew"); next_row += 1

        # --- Image selection ---
        section_label(left, "Images", row=next_row); next_row += 1

        self._btn_add_files = ctk.CTkButton(
            left, text="Add Files", command=self._add_files,
            fg_color=ACCENT, hover_color=ACCENT_HOVER,
            corner_radius=8, height=38,
            font=ctk.CTkFont(size=13, weight="bold"),
        )
        self._btn_add_files.grid(row=next_row, column=0, padx=16, pady=(0, 6), sticky="ew"); next_row += 1

        self._btn_add_folder = ctk.CTkButton(
            left, text="Add Folder", command=self._add_folder,
            fg_color="transparent", border_width=2, border_color=ACCENT,
            hover_color=ACCENT_HOVER, text_color=TEXT_MAIN,
            corner_radius=8, height=38,
            font=ctk.CTkFont(size=13),
        )
        self._btn_add_folder.grid(row=next_row, column=0, padx=16, pady=(0, 6), sticky="ew"); next_row += 1

        self._recursive_var = ctk.BooleanVar(value=False)
        self._chk_recursive = ctk.CTkCheckBox(
            left, text="Include subfolders",
            variable=self._recursive_var,
            font=ctk.CTkFont(size=12), text_color=TEXT_DIM,
            fg_color=ACCENT, hover_color=ACCENT_HOVER,
            corner_radius=4,
        )
        self._chk_recursive.grid(row=next_row, column=0, padx=16, pady=(0, 12), sticky="w"); next_row += 1

        # --- File list ---
        file_list_row = next_row; next_row += 1
        self._file_list_frame = ctk.CTkScrollableFrame(
            left, fg_color=BG_DARK, corner_radius=8, height=140,
        )
        self._file_list_frame.grid(row=file_list_row, column=0, padx=16, pady=(0, 8), sticky="nsew")
        left.rowconfigure(file_list_row, weight=1)

        self._file_count_label = ctk.CTkLabel(
            left, text="0 images selected",
            font=ctk.CTkFont(size=11), text_color=TEXT_DIM,
        )
        self._file_count_label.grid(row=next_row, column=0, padx=16, pady=(0, 4), sticky="w"); next_row += 1

        self._btn_clear = ctk.CTkButton(
            left, text="Clear All", command=self._clear_files,
            fg_color="transparent", hover_color="#313244",
            text_color=TEXT_DIM, height=30,
            font=ctk.CTkFont(size=12),
            corner_radius=6,
        )
        self._btn_clear.grid(row=next_row, column=0, padx=16, pady=(0, 12), sticky="ew"); next_row += 1

        # --- Output directory ---
        section_label(left, "Output", row=next_row); next_row += 1

        self._output_entry = ctk.CTkEntry(
            left, placeholder_text="results/",
            font=ctk.CTkFont(size=12), fg_color=BG_DARK,
            border_color=FIELD_BORDER, corner_radius=8, height=36,
        )
        self._output_entry.grid(row=next_row, column=0, padx=16, pady=(0, 6), sticky="ew"); next_row += 1
        self._output_entry.insert(0, str(self._output_dir))

        self._btn_browse_out = ctk.CTkButton(
            left, text="Browse...", command=self._browse_output,
            fg_color="transparent", border_width=1, border_color=FIELD_BORDER,
            hover_color=FIELD_BORDER, text_color=TEXT_DIM,
            corner_radius=8, height=30,
            font=ctk.CTkFont(size=12),
        )
        self._btn_browse_out.grid(row=next_row, column=0, padx=16, pady=(0, 16), sticky="ew"); next_row += 1

        # --- Run button ---
        self._btn_run = ctk.CTkButton(
            left, text="Digitise", command=self._start_processing,
            fg_color=ACCENT, hover_color=ACCENT_HOVER,
            corner_radius=10, height=46,
            font=ctk.CTkFont(size=15, weight="bold"),
        )
        self._btn_run.grid(row=next_row, column=0, padx=16, pady=(0, 16), sticky="ew")

    def _build_right_panel(self):
        right = ctk.CTkFrame(self._content, fg_color=SURFACE, corner_radius=12)
        right.grid(row=0, column=1, sticky="nsew")
        right.rowconfigure(1, weight=1)
        right.columnconfigure(0, weight=1)

        self._tab_view = ctk.CTkTabview(
            right, fg_color=SURFACE, segmented_button_fg_color=BG_DARK,
            segmented_button_selected_color=ACCENT,
            segmented_button_unselected_color="#313244",
            corner_radius=10,
        )
        self._tab_view.grid(row=0, column=0, rowspan=2, sticky="nsew", padx=8, pady=8)

        # Log tab
        tab_log = self._tab_view.add("Log")
        tab_log.rowconfigure(0, weight=1)
        tab_log.columnconfigure(0, weight=1)

        self._log_text = ctk.CTkTextbox(
            tab_log, fg_color=BG_DARK, corner_radius=8,
            font=ctk.CTkFont(family="Consolas", size=12),
            text_color=TEXT_MAIN, wrap="word",
            activate_scrollbars=True,
        )
        self._log_text.grid(row=0, column=0, sticky="nsew", padx=4, pady=4)
        self._log_text.configure(state="disabled")

        # Preview tab
        tab_preview = self._tab_view.add("Preview")
        tab_preview.rowconfigure(0, weight=1)
        tab_preview.columnconfigure(0, weight=1)

        self._preview_frame = ctk.CTkScrollableFrame(
            tab_preview, fg_color=BG_DARK, corner_radius=8,
        )
        self._preview_frame.grid(row=0, column=0, sticky="nsew", padx=4, pady=4)

        # Results tab
        tab_results = self._tab_view.add("Results")
        tab_results.rowconfigure(0, weight=1)
        tab_results.columnconfigure(0, weight=1)

        self._results_text = ctk.CTkTextbox(
            tab_results, fg_color=BG_DARK, corner_radius=8,
            font=ctk.CTkFont(family="Consolas", size=12),
            text_color=TEXT_MAIN, wrap="word",
            activate_scrollbars=True,
        )
        self._results_text.grid(row=0, column=0, sticky="nsew", padx=4, pady=4)
        self._results_text.configure(state="disabled")

    def _build_footer(self):
        footer = ctk.CTkFrame(self, fg_color="transparent", height=32)
        footer.pack(fill="x", padx=20, pady=(0, 8))

        self._progress = ctk.CTkProgressBar(
            footer, fg_color=BG_DARK, progress_color=ACCENT,
            corner_radius=4, height=6,
        )
        self._progress.pack(fill="x", pady=(0, 4))
        self._progress.set(0)

        self._footer_label = ctk.CTkLabel(
            footer, text="Ready",
            font=ctk.CTkFont(size=11), text_color=TEXT_DIM,
        )
        self._footer_label.pack(side="left")

    # ------------------------------------------------------------------
    # Azure credentials & connection
    # ------------------------------------------------------------------

    def _try_connect_from_env(self):
        """Attempt to load credentials from .env on startup."""
        try:
            endpoint, key = load_config()
            self._connect(endpoint, key, save=False)
        except ConfigError:
            self._update_cred_ui(connected=False)
            self._log("No credentials found. Click 'Connect to Azure' to get started.", StatusTag.INFO)

    def _open_credentials_dialog(self):
        """Open the modal credentials dialog, pre-filled with current values."""
        dialog = CredentialsDialog(self, endpoint=self._endpoint, key=self._key)
        self.wait_window(dialog)

        if dialog.result:
            endpoint, key = dialog.result
            self._connect(endpoint, key, save=True)

    def _connect(self, endpoint: str, key: str, save: bool = True):
        """Create the Azure client and optionally persist credentials to .env."""
        try:
            client = ImageAnalysisClient(
                endpoint=endpoint,
                credential=AzureKeyCredential(key),
            )
            self._client = client
            self._endpoint = endpoint
            self._key = key

            if save:
                self._save_env(endpoint, key)

            self._update_cred_ui(connected=True)
            self._log("Azure Vision connected.", StatusTag.SUCCESS)

        except Exception as exc:
            self._update_cred_ui(connected=False)
            self._log(f"Connection failed: {exc}", StatusTag.ERROR)

    def _disconnect(self):
        """Clear the active connection (does not delete .env)."""
        self._client = None
        self._endpoint = ""
        self._key = ""
        self._update_cred_ui(connected=False)
        self._log("Disconnected from Azure Vision.", StatusTag.INFO)

    def _update_cred_ui(self, connected: bool):
        """Refresh every credential-related widget to match current state."""
        if connected:
            # Header
            self._status_dot.configure(fg_color=SUCCESS)
            self._status_label.configure(text="Connected", text_color=SUCCESS)
            self._btn_creds_header.configure(text="Change")

            # Sidebar card
            self._cred_status_dot.configure(fg_color=SUCCESS)
            self._cred_status_text.configure(text="Connected", text_color=SUCCESS)

            # Show a truncated endpoint preview.
            preview = self._endpoint
            if len(preview) > 42:
                preview = preview[:39] + "..."
            self._cred_endpoint_preview.configure(text=preview)

            # Button label
            self._btn_credentials.configure(text="Edit Credentials")
            self._btn_disconnect.configure(state="normal")
        else:
            # Header
            self._status_dot.configure(fg_color=ERROR)
            self._status_label.configure(text="Not connected", text_color=ERROR)
            self._btn_creds_header.configure(text="Credentials")

            # Sidebar card
            self._cred_status_dot.configure(fg_color=ERROR)
            self._cred_status_text.configure(text="No credentials configured", text_color=TEXT_DIM)
            self._cred_endpoint_preview.configure(text="")

            # Button label
            self._btn_credentials.configure(text="Connect to Azure")
            self._btn_disconnect.configure(state="disabled")

    @staticmethod
    def _save_env(endpoint: str, key: str):
        """Write credentials to .env in the application directory.

        Preserves any other variables already present in the file.
        """
        env_path = Path(__file__).resolve().parent / ".env"
        existing: dict[str, str] = {}

        # Read existing .env lines so we don't clobber unrelated vars.
        if env_path.is_file():
            for line in env_path.read_text(encoding="utf-8").splitlines():
                line = line.strip()
                if line and not line.startswith("#") and "=" in line:
                    k, _, v = line.partition("=")
                    existing[k.strip()] = v.strip()

        existing["AZURE_VISION_ENDPOINT"] = endpoint
        existing["AZURE_VISION_KEY"] = key

        lines = [f"{k}={v}" for k, v in existing.items()]
        env_path.write_text("\n".join(lines) + "\n", encoding="utf-8")

    # ------------------------------------------------------------------
    # File management
    # ------------------------------------------------------------------

    def _add_files(self):
        paths = filedialog.askopenfilenames(
            title="Select Images",
            filetypes=[("Images", "*.jpg *.jpeg *.png"), ("All files", "*.*")],
        )
        added = 0
        for p in paths:
            path = Path(p).resolve()
            if path not in self._image_paths:
                self._image_paths.append(path)
                added += 1
        if added:
            self._refresh_file_list()
            self._log(f"Added {added} file(s).", StatusTag.INFO)

    def _add_folder(self):
        folder = filedialog.askdirectory(title="Select Folder")
        if not folder:
            return
        try:
            images = collect_images(
                Path(folder).resolve(),
                recursive=self._recursive_var.get(),
            )
            added = 0
            for img in images:
                if img not in self._image_paths:
                    self._image_paths.append(img)
                    added += 1
            self._refresh_file_list()
            self._log(f"Added {added} image(s) from folder.", StatusTag.INFO)
        except ValidationError as exc:
            self._log(str(exc), StatusTag.WARNING)

    def _clear_files(self):
        self._image_paths.clear()
        self._refresh_file_list()
        self._log("Cleared image list.", StatusTag.INFO)

    def _refresh_file_list(self):
        for widget in self._file_list_frame.winfo_children():
            widget.destroy()

        for i, path in enumerate(self._image_paths):
            row = ctk.CTkFrame(self._file_list_frame, fg_color="transparent", height=28)
            row.pack(fill="x", pady=1)

            name_label = ctk.CTkLabel(
                row, text=f"  {path.name}",
                font=ctk.CTkFont(size=12), text_color=TEXT_MAIN,
                anchor="w",
            )
            name_label.pack(side="left", fill="x", expand=True)

            size_mb = path.stat().st_size / (1024 * 1024)
            size_label = ctk.CTkLabel(
                row, text=f"{size_mb:.1f} MB",
                font=ctk.CTkFont(size=11), text_color=TEXT_DIM,
            )
            size_label.pack(side="right", padx=(0, 4))

            remove_btn = ctk.CTkButton(
                row, text="x", width=24, height=24,
                fg_color="transparent", hover_color="#313244",
                text_color=TEXT_DIM, corner_radius=4,
                font=ctk.CTkFont(size=11),
                command=lambda idx=i: self._remove_file(idx),
            )
            remove_btn.pack(side="right")

        count = len(self._image_paths)
        self._file_count_label.configure(text=f"{count} image{'s' if count != 1 else ''} selected")

    def _remove_file(self, idx: int):
        if 0 <= idx < len(self._image_paths):
            removed = self._image_paths.pop(idx)
            self._refresh_file_list()
            self._log(f"Removed {removed.name}.", StatusTag.INFO)

    def _browse_output(self):
        folder = filedialog.askdirectory(title="Select Output Directory")
        if folder:
            self._output_dir = Path(folder).resolve()
            self._output_entry.delete(0, "end")
            self._output_entry.insert(0, str(self._output_dir))

    # ------------------------------------------------------------------
    # Image preview
    # ------------------------------------------------------------------

    def _show_preview(self, image_path: Path, result: dict):
        card = ctk.CTkFrame(self._preview_frame, fg_color=SURFACE, corner_radius=10)
        card.pack(fill="x", padx=4, pady=6)

        ctk.CTkLabel(
            card, text=image_path.name,
            font=ctk.CTkFont(size=13, weight="bold"), text_color=TEXT_MAIN,
        ).pack(anchor="w", padx=12, pady=(10, 4))

        try:
            pil_img = Image.open(image_path)
            pil_img.thumbnail((500, 300))
            tk_img = ctk.CTkImage(light_image=pil_img, dark_image=pil_img, size=pil_img.size)
            img_label = ctk.CTkLabel(card, image=tk_img, text="")
            img_label.image = tk_img
            img_label.pack(padx=12, pady=4)
        except Exception:
            ctk.CTkLabel(
                card, text="(preview unavailable)", text_color=TEXT_DIM,
                font=ctk.CTkFont(size=11),
            ).pack(padx=12, pady=4)

        summary = result.get("text_summary", "(no text detected)")
        text_box = ctk.CTkTextbox(
            card, fg_color=BG_DARK, corner_radius=6,
            font=ctk.CTkFont(family="Consolas", size=11),
            text_color=TEXT_MAIN, height=100, wrap="word",
        )
        text_box.pack(fill="x", padx=12, pady=(4, 10))
        text_box.insert("1.0", summary)
        text_box.configure(state="disabled")

        low = result.get("low_confidence_words")
        if low:
            ctk.CTkLabel(
                card,
                text=f"  {len(low)} low-confidence word(s): {', '.join(low[:8])}",
                font=ctk.CTkFont(size=11), text_color=WARNING,
            ).pack(anchor="w", padx=12, pady=(0, 8))

    # ------------------------------------------------------------------
    # Processing
    # ------------------------------------------------------------------

    def _start_processing(self):
        if self._processing:
            return

        if not self._client:
            # Prompt them to connect instead of a generic error.
            self._open_credentials_dialog()
            if not self._client:
                return

        if not self._image_paths:
            messagebox.showwarning("No Images", "Add at least one image first.")
            return

        entry_text = self._output_entry.get().strip()
        if entry_text:
            self._output_dir = Path(entry_text).resolve()

        self._processing = True
        self._results.clear()
        self._btn_run.configure(state="disabled", text="Processing...")
        self._progress.set(0)

        for w in self._preview_frame.winfo_children():
            w.destroy()

        thread = threading.Thread(target=self._process_images, daemon=True)
        thread.start()

    def _process_images(self):
        total = len(self._image_paths)
        self._ui_log(f"Starting batch of {total} image(s)...", StatusTag.ACCENT)

        for idx, img in enumerate(self._image_paths, start=1):
            self._ui_footer(f"[{idx}/{total}] Analysing {img.name}...")
            self._ui_log(f"[{idx}/{total}] {img.name}", StatusTag.INFO)

            try:
                result = analyse_image(self._client, img)
                self._results.append(result)

                out_path = save_result(result, self._output_dir)

                blocks = result["blocks"]
                lines = sum(len(b["lines"]) for b in blocks)
                self._ui_log(
                    f"  {len(blocks)} block(s), {lines} line(s) -> {out_path.name}",
                    StatusTag.SUCCESS,
                )

                self.after(0, self._show_preview, img, result)

            except HttpResponseError as exc:
                self._ui_log(f"  API error ({exc.status_code}): {exc.message}", StatusTag.ERROR)
            except OSError as exc:
                self._ui_log(f"  I/O error: {exc}", StatusTag.ERROR)

            self.after(0, self._progress.set, idx / total)

            if idx < total:
                time.sleep(REQUEST_DELAY_SECONDS)

        if self._results:
            combined_path = self._output_dir / "_all_results.json"
            self._output_dir.mkdir(parents=True, exist_ok=True)
            with open(combined_path, "w", encoding="utf-8") as f:
                json.dump(self._results, f, indent=2, ensure_ascii=False)
            self._ui_log(f"Combined JSON -> {combined_path}", StatusTag.SUCCESS)
            self.after(0, self._show_results_json)

        self._ui_log(
            f"Done. {len(self._results)}/{total} image(s) processed.",
            StatusTag.ACCENT,
        )
        self.after(0, self._finish_processing)

    def _finish_processing(self):
        self._processing = False
        self._btn_run.configure(state="normal", text="Digitise")
        self._footer_label.configure(text=f"Done — {len(self._results)} result(s)")
        self._progress.set(1)

    def _show_results_json(self):
        self._results_text.configure(state="normal")
        self._results_text.delete("1.0", "end")
        self._results_text.insert("1.0", json.dumps(self._results, indent=2, ensure_ascii=False))
        self._results_text.configure(state="disabled")

    # ------------------------------------------------------------------
    # Logging helpers (thread-safe)
    # ------------------------------------------------------------------

    def _log(self, message: str, color: str = TEXT_MAIN):
        ts = datetime.now().strftime("%H:%M:%S")
        self._log_text.configure(state="normal")
        self._log_text.insert("end", f"[{ts}]  {message}\n")
        self._log_text.configure(state="disabled")
        self._log_text.see("end")

    def _ui_log(self, message: str, color: str = TEXT_MAIN):
        self.after(0, self._log, message, color)

    def _ui_footer(self, text: str):
        self.after(0, self._footer_label.configure, {"text": text})


# ---------------------------------------------------------------------------
# Helpers
# ---------------------------------------------------------------------------

def section_label(parent, text: str, row: int):
    label = ctk.CTkLabel(
        parent, text=text.upper(),
        font=ctk.CTkFont(size=11, weight="bold"),
        text_color=TEXT_DIM,
    )
    label.grid(row=row, column=0, padx=16, pady=(16, 8), sticky="w")


# ---------------------------------------------------------------------------
# Entry point
# ---------------------------------------------------------------------------

if __name__ == "__main__":
    app = DigitiserApp()
    app.mainloop()
