import sys
import tempfile
import threading
from pathlib import Path
from tkinter import filedialog, messagebox
from typing import Any

import cv2
import customtkinter as ctk
from PIL import Image

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT))
sys.path.insert(0, str(ROOT / "modules" / "tampering"))

from modules.ocr.ocr_module import extract_ocr
from modules.validation.validation import validate_document
from modules.tampering.analyzer import analyze_document
from modules.face_verification.verify_face import verify_live_against_document

ctk.set_appearance_mode("dark")
ctk.set_default_color_theme("blue")

# --- Theme Palette ---
BG_MAIN = "#0B1120"
BG_SIDEBAR = "#111827"
BG_CARD = "#1E293B"
BG_CARD_ALT = "#0F172A"
BORDER_SUBTLE = "#334155"
TEXT_PRIMARY = "#F8FAFC"
TEXT_MUTED = "#94A3B8"

ACCENT_BLUE = "#38BDF8"
BTN_PRIMARY = "#2563EB"
BTN_PRIMARY_HOVER = "#1D4ED8"
STATUS_PASS = "#10B981"
STATUS_WARN = "#F59E0B"
STATUS_FAIL = "#EF4444"
STATUS_IDLE = "#475569"

TABS = [
    ("upload", "1. Upload Document"),
    ("scan", "2. Document Scan"),
    ("validation", "3. Validation"),
    ("tampering", "4. Tampering Check"),
    ("biometrics", "5. Live Biometrics"),
]


def _pick(data: Any, keys: list[str], default: str = "—") -> str:
    """Safely extract a human-readable value from nested dicts."""
    if not isinstance(data, dict):
        return default
    for k in keys:
        if k in data and data[k] not in (None, "", []):
            val = data[k]
            if isinstance(val, (list, tuple)):
                return ", ".join(str(x) for x in val)
            return str(val)
    for v in data.values():
        if isinstance(v, dict):
            found = _pick(v, keys, default="")
            if found:
                return found
    return default


class CameraPopup(ctk.CTkToplevel):
    """Modal live camera window for capturing a selfie."""

    def __init__(self, parent, on_capture):
        super().__init__(parent)
        self.title("PRISM — Live Selfie Capture")
        self.geometry("680x580")
        self.configure(fg_color=BG_MAIN)
        self.resizable(False, False)
        self.grab_set()

        self.on_capture = on_capture
        try:
            self.cap = cv2.VideoCapture(0)
        except cv2.error:
            self.cap = None
        self.current_frame = None
        self.running = True

        ctk.CTkLabel(
            self,
            text="Live Biometric Capture",
            font=ctk.CTkFont(size=20, weight="bold"),
            text_color=TEXT_PRIMARY,
        ).pack(pady=(16, 2))
        ctk.CTkLabel(
            self,
            text="Align your face inside the frame and click Capture Selfie.",
            text_color=TEXT_MUTED,
        ).pack(pady=(0, 12))

        self.video_label = ctk.CTkLabel(
            self,
            text="Starting camera...",
            width=600,
            height=400,
            fg_color=BG_CARD_ALT,
            corner_radius=12,
        )
        self.video_label.pack(padx=20, pady=6)

        btn_row = ctk.CTkFrame(self, fg_color="transparent")
        btn_row.pack(pady=14)

        ctk.CTkButton(
            btn_row,
            text="Capture Selfie",
            height=40,
            width=180,
            fg_color=STATUS_PASS,
            hover_color="#059669",
            font=ctk.CTkFont(size=14, weight="bold"),
            command=self.capture,
        ).pack(side="left", padx=8)

        ctk.CTkButton(
            btn_row,
            text="Cancel",
            height=40,
            width=110,
            fg_color=BG_CARD,
            hover_color=BORDER_SUBTLE,
            command=self.close,
        ).pack(side="left", padx=8)

        self.protocol("WM_DELETE_WINDOW", self.close)
        self._update_frame()

    def _update_frame(self):
        if not self.running:
            return
        try:
            if self.cap is not None and self.cap.isOpened():
                ret, frame = self.cap.read()
                if ret:
                    frame = cv2.flip(frame, 1)
                    self.current_frame = frame.copy()

                    h, w, _ = frame.shape
                    cx, cy = w // 2, h // 2
                    bw, bh = int(w * 0.36), int(h * 0.62)
                    cv2.rectangle(
                        frame,
                        (cx - bw // 2, cy - bh // 2),
                        (cx + bw // 2, cy + bh // 2),
                        (56, 189, 248),
                        2,
                    )

                    rgb = cv2.cvtColor(frame, cv2.COLOR_BGR2RGB)
                    img = Image.fromarray(rgb)
                    ctk_img = ctk.CTkImage(light_image=img, dark_image=img, size=(600, 400))
                    self.video_label.configure(image=ctk_img, text="")
                    self.video_label.image = ctk_img
            elif self.cap is None:
                self.video_label.configure(text="Camera unavailable. Check camera permissions and OpenCV installation.")
        except cv2.error:
            self.video_label.configure(text="Camera preview failed. Close other camera apps and check macOS camera permissions.")
            self.running = False
            return
        self.after(30, self._update_frame)

    def capture(self):
        if self.current_frame is None:
            messagebox.showerror("Camera Error", "No camera frame available.")
            return
        tmp = tempfile.NamedTemporaryFile(delete=False, suffix=".jpg")
        try:
            written = cv2.imwrite(tmp.name, self.current_frame)
        except cv2.error:
            written = False
        if not written:
            Path(tmp.name).unlink(missing_ok=True)
            messagebox.showerror("Camera Error", "Could not save the captured frame. Check OpenCV and camera permissions.")
            return
        self.close()
        self.on_capture(tmp.name)

    def close(self):
        self.running = False
        if self.cap is not None:
            try:
                self.cap.release()
            except cv2.error:
                pass
        self.destroy()


class PrismApp(ctk.CTk):
    def __init__(self):
        super().__init__()
        self.title("PRISM — Identity & Document Screening")
        self.geometry("1120x720")
        self.minsize(980, 660)
        self.configure(fg_color=BG_MAIN)

        self.doc_path: str | None = None
        self.selfie_path: str | None = None
        self.active_tab = "upload"
        self.nav_buttons: dict[str, dict] = {}
        self.pages: dict[str, ctk.CTkFrame] = {}

        self._build_layout()
        self.show_tab("upload")

    # --- Layout ---
    def _build_layout(self):
        self.grid_columnconfigure(1, weight=1)
        self.grid_rowconfigure(0, weight=1)

        # Sidebar
        sidebar = ctk.CTkFrame(self, width=240, fg_color=BG_SIDEBAR, corner_radius=0)
        sidebar.grid(row=0, column=0, sticky="nsew")
        sidebar.grid_propagate(False)

        ctk.CTkLabel(
            sidebar,
            text="PRISM",
            font=ctk.CTkFont(size=26, weight="bold"),
            text_color=TEXT_PRIMARY,
        ).pack(anchor="w", padx=22, pady=(24, 0))
        ctk.CTkLabel(
            sidebar,
            text="Document Screening Suite",
            font=ctk.CTkFont(size=12),
            text_color=TEXT_MUTED,
        ).pack(anchor="w", padx=22, pady=(0, 26))

        for tab_id, label in TABS:
            row = ctk.CTkFrame(sidebar, fg_color="transparent")
            row.pack(fill="x", padx=14, pady=4)

            btn = ctk.CTkButton(
                row,
                text=f"  {label}",
                anchor="w",
                height=42,
                corner_radius=8,
                fg_color="transparent",
                hover_color=BG_CARD,
                text_color=TEXT_MUTED,
                font=ctk.CTkFont(size=13, weight="bold"),
                command=lambda t=tab_id: self.show_tab(t),
            )
            btn.pack(side="left", fill="x", expand=True)

            dot = ctk.CTkLabel(
                row, text="●", width=20, text_color=STATUS_IDLE, font=ctk.CTkFont(size=14)
            )
            dot.pack(side="right", padx=(4, 4))

            self.nav_buttons[tab_id] = {"btn": btn, "dot": dot}

        ctk.CTkButton(
            sidebar,
            text="New Screening",
            height=38,
            corner_radius=8,
            fg_color=BG_CARD,
            hover_color=BORDER_SUBTLE,
            text_color=TEXT_PRIMARY,
            font=ctk.CTkFont(size=13, weight="bold"),
            command=self.reset_all,
        ).pack(side="bottom", fill="x", padx=18, pady=20)

        # Main Content Area
        self.content = ctk.CTkFrame(self, fg_color=BG_MAIN, corner_radius=0)
        self.content.grid(row=0, column=1, sticky="nsew", padx=24, pady=20)
        self.content.grid_columnconfigure(0, weight=1)
        self.content.grid_rowconfigure(0, weight=1)

        self._build_upload_page()
        self._build_scan_page()
        self._build_validation_page()
        self._build_tampering_page()
        self._build_biometrics_page()

    # --- Page Builders ---
    def _make_page(self, tab_id: str, title: str, subtitle: str) -> ctk.CTkScrollableFrame:
        outer = ctk.CTkFrame(self.content, fg_color="transparent")
        outer.grid(row=0, column=0, sticky="nsew")
        outer.grid_columnconfigure(0, weight=1)
        outer.grid_rowconfigure(1, weight=1)

        header = ctk.CTkFrame(outer, fg_color="transparent")
        header.grid(row=0, column=0, sticky="ew", pady=(0, 14))

        ctk.CTkLabel(
            header,
            text=title,
            font=ctk.CTkFont(size=22, weight="bold"),
            text_color=TEXT_PRIMARY,
        ).pack(anchor="w")
        ctk.CTkLabel(
            header,
            text=subtitle,
            font=ctk.CTkFont(size=13),
            text_color=TEXT_MUTED,
        ).pack(anchor="w", pady=(2, 0))

        body = ctk.CTkScrollableFrame(outer, fg_color="transparent")
        body.grid(row=1, column=0, sticky="nsew")
        self.pages[tab_id] = outer
        return body

    def _build_upload_page(self):
        body = self._make_page(
            "upload",
            "Upload Identity Document",
            "Select a passport, visa, Aadhaar, PAN, driving licence, or voter ID image.",
        )

        card = ctk.CTkFrame(
            body, fg_color=BG_CARD, corner_radius=14, border_width=1, border_color=BORDER_SUBTLE
        )
        card.pack(fill="x", pady=8)

        self.preview_label = ctk.CTkLabel(
            card,
            text="No document selected\nSupported: JPG, PNG, WEBP",
            height=300,
            fg_color=BG_CARD_ALT,
            corner_radius=10,
            text_color=TEXT_MUTED,
        )
        self.preview_label.pack(fill="x", padx=20, pady=(20, 14))

        controls = ctk.CTkFrame(card, fg_color="transparent")
        controls.pack(fill="x", padx=20, pady=(0, 20))

        left_meta = ctk.CTkFrame(controls, fg_color="transparent")
        left_meta.pack(side="left")

        self.file_name_lbl = ctk.CTkLabel(
            left_meta,
            text="Ready for upload",
            font=ctk.CTkFont(size=13, weight="bold"),
            text_color=TEXT_MUTED,
        )
        self.file_name_lbl.pack(side="left")

        self.doc_type_badge = ctk.CTkLabel(
            left_meta,
            text="Type: UNKNOWN",
            font=ctk.CTkFont(size=12),
            text_color=TEXT_MUTED,
            fg_color=BG_CARD_ALT,
            corner_radius=6,
            padx=10,
            pady=4,
        )
        self.doc_type_badge.pack(side="left", padx=(12, 0))

        self.start_btn = ctk.CTkButton(
            controls,
            text="Start Screening →",
            height=40,
            width=170,
            corner_radius=8,
            fg_color=BTN_PRIMARY,
            hover_color=BTN_PRIMARY_HOVER,
            font=ctk.CTkFont(size=14, weight="bold"),
            state="disabled",
            command=self.start_pipeline,
        )
        self.start_btn.pack(side="right", padx=(10, 0))

        ctk.CTkButton(
            controls,
            text="Browse Document",
            height=40,
            width=155,
            corner_radius=8,
            fg_color=BG_CARD_ALT,
            hover_color=BORDER_SUBTLE,
            text_color=TEXT_PRIMARY,
            font=ctk.CTkFont(size=13, weight="bold"),
            command=self.pick_document,
        ).pack(side="right")

    def _build_scan_page(self):
        self.scan_body = self._make_page(
            "scan",
            "Document Scan (OCR)",
            "Extracted Machine Readable Zone (MRZ) and visual identity fields.",
        )
        ctk.CTkLabel(
            self.scan_body, text="Waiting for document scan...", text_color=TEXT_MUTED
        ).pack(pady=40)

    def _build_validation_page(self):
        self.val_body = self._make_page(
            "validation",
            "Data & Watchlist Validation",
            "ICAO check-digit verification, expiry validation, and watchlist screening.",
        )
        ctk.CTkLabel(
            self.val_body, text="Waiting for validation...", text_color=TEXT_MUTED
        ).pack(pady=40)

    def _build_tampering_page(self):
        self.tamper_body = self._make_page(
            "tampering",
            "Tampering Forensics",
            "Error Level Analysis (ELA), metadata integrity, and stamp inspection.",
        )
        ctk.CTkLabel(
            self.tamper_body, text="Waiting for tampering analysis...", text_color=TEXT_MUTED
        ).pack(pady=40)

    def _build_biometrics_page(self):
        self.bio_body = self._make_page(
            "biometrics",
            "Live Biometric Verification",
            "Real-time selfie capture and facial similarity verification.",
        )
        ctk.CTkLabel(
            self.bio_body,
            text="Camera will open automatically after tampering analysis completes.",
            text_color=TEXT_MUTED,
        ).pack(pady=40)

    # --- Navigation & UI Helpers ---
    def show_tab(self, tab_id: str):
        self.active_tab = tab_id
        for tid, page in self.pages.items():
            if tid == tab_id:
                page.tkraise()
                self.nav_buttons[tid]["btn"].configure(fg_color=BG_CARD, text_color=TEXT_PRIMARY)
            else:
                self.nav_buttons[tid]["btn"].configure(fg_color="transparent", text_color=TEXT_MUTED)

    def set_step_status(self, tab_id: str, status: str):
        color = {
            "idle": STATUS_IDLE,
            "running": ACCENT_BLUE,
            "pass": STATUS_PASS,
            "warn": STATUS_WARN,
            "fail": STATUS_FAIL,
        }.get(status, STATUS_IDLE)
        self.after(0, lambda: self.nav_buttons[tab_id]["dot"].configure(text_color=color))

    def _clear_frame(self, frame):
        for child in frame.winfo_children():
            child.destroy()

    def _add_kv_card(self, parent, title: str, rows: list[tuple[str, str]]):
        card = ctk.CTkFrame(
            parent, fg_color=BG_CARD, corner_radius=12, border_width=1, border_color=BORDER_SUBTLE
        )
        card.pack(fill="x", pady=8)

        ctk.CTkLabel(
            card, text=title, font=ctk.CTkFont(size=15, weight="bold"), text_color=TEXT_PRIMARY
        ).pack(anchor="w", padx=20, pady=(16, 10))

        grid = ctk.CTkFrame(card, fg_color="transparent")
        grid.pack(fill="x", padx=20, pady=(0, 16))
        grid.grid_columnconfigure(1, weight=1)

        for idx, (k, v) in enumerate(rows):
            ctk.CTkLabel(
                grid, text=k, text_color=TEXT_MUTED, font=ctk.CTkFont(size=13)
            ).grid(row=idx, column=0, sticky="w", pady=6, padx=(0, 32))
            ctk.CTkLabel(
                grid, text=v, text_color=TEXT_PRIMARY, font=ctk.CTkFont(size=13, weight="bold")
            ).grid(row=idx, column=1, sticky="w", pady=6)

    def _add_status_row(self, parent, label: str, passed: bool | None, detail: str = ""):
        row = ctk.CTkFrame(
            parent, fg_color=BG_CARD, corner_radius=10, border_width=1, border_color=BORDER_SUBTLE
        )
        row.pack(fill="x", pady=5)

        left = ctk.CTkFrame(row, fg_color="transparent")
        left.pack(side="left", padx=18, pady=12)
        ctk.CTkLabel(
            left, text=label, font=ctk.CTkFont(size=14, weight="bold"), text_color=TEXT_PRIMARY
        ).pack(anchor="w")
        if detail:
            ctk.CTkLabel(
                left, text=detail, font=ctk.CTkFont(size=12), text_color=TEXT_MUTED
            ).pack(anchor="w", pady=(2, 0))

        if passed is not None:
            txt, bg = ("PASSED", STATUS_PASS) if passed else ("FLAGGED", STATUS_FAIL)
            ctk.CTkLabel(
                row,
                text=txt,
                width=86,
                height=28,
                corner_radius=6,
                fg_color=bg,
                text_color="#0B1120",
                font=ctk.CTkFont(size=11, weight="bold"),
            ).pack(side="right", padx=18)

    # --- Actions ---
    def pick_document(self):
        path = filedialog.askopenfilename(
            filetypes=[("Images", "*.jpg *.jpeg *.png *.webp *.bmp")]
        )
        if not path:
            return
        self.doc_path = path
        img = Image.open(path)
        img.thumbnail((560, 270))
        ctk_img = ctk.CTkImage(light_image=img, dark_image=img, size=img.size)
        self.preview_label.configure(image=ctk_img, text="")
        self.preview_label.image = ctk_img
        self.file_name_lbl.configure(text=Path(path).name, text_color=TEXT_PRIMARY)
        self.doc_type_badge.configure(text="Type: UNKNOWN")
        self.start_btn.configure(state="normal")
        self.set_step_status("upload", "pass")

    def reset_all(self):
        self.doc_path = None
        self.selfie_path = None
        self.preview_label.configure(
            image=None, text="No document selected\nSupported: JPG, PNG, WEBP"
        )
        self.file_name_lbl.configure(text="Ready for upload", text_color=TEXT_MUTED)
        self.doc_type_badge.configure(text="Type: UNKNOWN")
        self.start_btn.configure(state="disabled")
        for tid, _ in TABS:
            self.set_step_status(tid, "idle")
        self.show_tab("upload")

    def start_pipeline(self):
        if not self.doc_path:
            return
        self.start_btn.configure(state="disabled")
        self.show_tab("scan")
        threading.Thread(target=self._run_screening_worker, daemon=True).start()

    # --- Pipeline Worker ---
    def _run_screening_worker(self):
        # 1. OCR Scan
        self.set_step_status("scan", "running")
        try:
            ocr_result = extract_ocr(self.doc_path)
            doc_type = _pick(ocr_result, ["document_type", "doc_type", "type"], "UNKNOWN").upper()
            self.after(0, lambda dt=doc_type: self.doc_type_badge.configure(text=f"Type: {dt}"))
            self.after(0, lambda: self._render_scan(ocr_result))
            self.set_step_status("scan", "pass")
        except Exception as e:
            self.set_step_status("scan", "fail")
            self.after(0, lambda err=str(e): self._render_error(self.scan_body, "OCR Scan Failed", err))
            return

        # 2. Validation
        self.after(0, lambda: self.show_tab("validation"))
        self.set_step_status("validation", "running")
        try:
            val_result = validate_document(ocr_result)
            self.after(0, lambda: self._render_validation(val_result))
            self.set_step_status("validation", "pass" if val_result.get("valid") is True else "fail")
        except Exception as e:
            self.set_step_status("validation", "fail")
            self.after(0, lambda err=str(e): self._render_error(self.val_body, "Validation Failed", err))
            return

        # 3. Tampering Forensics
        self.after(0, lambda: self.show_tab("tampering"))
        self.set_step_status("tampering", "running")
        try:
            tamper_result = analyze_document(self.doc_path)
            self.after(0, lambda: self._render_tampering(tamper_result))
            verdict = str(tamper_result.get("verdict") or "UNAVAILABLE").upper()
            status = "pass" if verdict == "CLEAN" else "fail" if verdict in {"TAMPERED", "SUSPICIOUS"} else "warn"
            self.set_step_status("tampering", status)
        except Exception as e:
            self.set_step_status("tampering", "fail")
            self.after(
                0, lambda err=str(e): self._render_error(self.tamper_body, "Tampering Analysis Failed", err)
            )
            return

        if val_result.get("valid") is not True:
            self.set_step_status("biometrics", "warn")
            self.after(0, lambda: self._render_biometrics_skipped())
            self.after(0, lambda: self.show_tab("validation"))
            return

        # 4. Live Biometrics Camera Popup
        self.after(0, lambda: self.show_tab("biometrics"))
        self.set_step_status("biometrics", "warn")
        self.after(300, self._open_camera_popup)

    # --- Renderers ---
    def _render_error(self, parent, title: str, msg: str):
        self._clear_frame(parent)
        self._add_status_row(parent, title, False, msg)

    def _render_scan(self, data: Any):
        self._clear_frame(self.scan_body)
        rows = [
            ("Document Type", _pick(data, ["document_type", "doc_type", "type"], "UNKNOWN").upper()),
            ("Full Name", _pick(data, ["full_name", "name", "surname", "given_names"])),
            ("Document Number", _pick(data, ["document_number", "passport_number", "number"])),
            ("Nationality", _pick(data, ["nationality", "country", "issuing_country"])),
            ("Date of Birth", _pick(data, ["date_of_birth", "dob", "birth_date"])),
            ("Expiry Date", _pick(data, ["expiry_date", "date_of_expiry", "expiration_date"])),
            ("Sex", _pick(data, ["sex", "gender"])),
        ]
        self._add_kv_card(self.scan_body, "Extracted Identity Details", rows)

    def _render_validation(self, data: Any):
        self._clear_frame(self.val_body)
        if isinstance(data, dict):
            overall = data.get("valid", data.get("is_valid", False))
            self._add_status_row(
                self.val_body,
                "Overall Document Validation",
                bool(overall),
                _pick(
                    data,
                    ["summary", "status", "message"],
                    "All automated checks passed." if overall else "Document checks require review.",
                ),
            )
            checks = data.get("checks") or data.get("mrz_checks") or {}
            if isinstance(checks, dict):
                for k, v in checks.items():
                    label = k.replace("_", " ").title()
                    self._add_status_row(self.val_body, label, v if isinstance(v, bool) else None)
            watchlist = data.get("watchlist_hit", data.get("watchlist"))
            available = data.get("watchlist_available")
            if watchlist is not None or available is not None:
                hit = bool(watchlist)
                if hit:
                    status, detail = False, data.get("watchlist_reason") or "Potential watchlist match detected."
                elif available is False:
                    status, detail = None, "Unavailable; no watchlist source is configured or reachable."
                else:
                    status, detail = True, "No adverse match found."
                self._add_status_row(self.val_body, "Watchlist Screening", status, detail)
        else:
            self._add_status_row(self.val_body, "Validation Completed", True, str(data))

    def _render_tampering(self, data: Any):
        self._clear_frame(self.tamper_body)
        if isinstance(data, dict):
            verdict = _pick(data, ["verdict"], "UNAVAILABLE").upper()
            score = data.get("tampering_score", data.get("risk_score", data.get("score", data.get("tamper_score"))))
            is_clean = True if verdict == "CLEAN" else False if verdict in ("TAMPERED", "HIGH", "REJECTED", "FAIL", "SUSPICIOUS") else None
            score_text = f"Composite risk score: {score}/100" if score is not None else "Composite risk score unavailable; insufficient usable signals."

            self._add_status_row(
                self.tamper_body,
                f"Forensic Verdict: {verdict}",
                is_clean,
                score_text if score is not None else "No composite score: configure TruFor or provide a signal-supported image.",
            )
            quality = data.get("quality") or {}
            if isinstance(quality, dict) and quality:
                image_format = quality.get("format") or "Unknown format"
                width, height = quality.get("width"), quality.get("height")
                dimensions = f"{width} × {height} px" if width and height else "Dimensions unavailable"
                file_size = quality.get("file_size_bytes")
                size_text = f"{file_size / 1024:.0f} KB" if isinstance(file_size, (int, float)) else "Size unavailable"
                blur = quality.get("blur_score")
                blur_text = f"{blur:.1f}" if isinstance(blur, (int, float)) else "Unavailable"
                self._add_status_row(
                    self.tamper_body,
                    "Image Quality",
                    quality.get("accepted") if isinstance(quality.get("accepted"), bool) else None,
                    f"{image_format} · {dimensions} · {size_text} · sharpness score {blur_text}",
                )
            signals = data.get("signals") or {}
            if isinstance(signals, dict):
                for sig_name, sig_val in signals.items():
                    if not isinstance(sig_val, dict):
                        self._add_status_row(self.tamper_body, f"{sig_name.upper()} Check", None, str(sig_val))
                        continue
                    signal_score = sig_val.get("score")
                    flags = sig_val.get("flags") or []
                    flag_messages = {
                        "trufor_url_not_set": "TruFor is not connected. Set TRUFOR_URL to enable its AI forensic signal.",
                        "skipped_lossless_format": "ELA needs the original JPEG. This lossless image format is skipped.",
                        "skipped_no_templates": "No stamp reference templates are configured for comparison.",
                        "no_exif_metadata": "No EXIF metadata was present. Its absence alone cannot determine authenticity.",
                        "no_stamp_detected": "No stamp-like region was detected in the image.",
                    }
                    readable_flags = [
                        flag_messages.get(str(flag), str(flag).replace("_", " "))
                        for flag in flags
                    ]
                    detail = _pick(sig_val, ["status", "message", "summary"], "")
                    if signal_score is None:
                        detail = "; ".join(readable_flags) or detail or "Signal unavailable."
                    else:
                        detail = f"Signal score: {signal_score}" + (f" · {'; '.join(readable_flags)}" if readable_flags else "")
                    passed = sig_val.get("passed")
                    if passed not in (True, False):
                        passed = None
                    self._add_status_row(
                        self.tamper_body, f"{sig_name.upper()} Check", passed, detail
                    )
            trufor = signals.get("trufor") if isinstance(signals.get("trufor"), dict) else {}
            ela = signals.get("ela") if isinstance(signals.get("ela"), dict) else {}
            overlay_path = data.get("overlay_path")
            has_heatmap = bool(trufor.get("available") or ela.get("reliable"))
            if has_heatmap and overlay_path and Path(overlay_path).is_file():
                try:
                    overlay = Image.open(overlay_path).convert("RGB")
                    overlay.thumbnail((900, 440))
                    overlay_image = ctk.CTkImage(light_image=overlay, dark_image=overlay, size=overlay.size)
                    overlay_card = ctk.CTkFrame(
                        self.tamper_body,
                        fg_color=BG_CARD,
                        corner_radius=12,
                        border_width=1,
                        border_color=BORDER_SUBTLE,
                    )
                    overlay_card.pack(fill="x", pady=8)
                    ctk.CTkLabel(
                        overlay_card,
                        text="Forensic Heatmap",
                        font=ctk.CTkFont(size=15, weight="bold"),
                        text_color=TEXT_PRIMARY,
                    ).pack(anchor="w", padx=18, pady=(14, 8))
                    image_label = ctk.CTkLabel(overlay_card, image=overlay_image, text="")
                    image_label.image = overlay_image
                    image_label.pack(padx=18, pady=(0, 16))
                except (OSError, ValueError):
                    self._add_status_row(self.tamper_body, "Forensic Heatmap", None, "The heatmap image could not be opened.")
        else:
            self._add_status_row(self.tamper_body, "Tampering Analysis Completed", True, str(data))

    # --- Live Camera & Face Verification ---
    def _open_camera_popup(self):
        CameraPopup(self, on_capture=self._on_selfie_captured)

    def _on_selfie_captured(self, selfie_path: str):
        self.selfie_path = selfie_path
        self.set_step_status("biometrics", "running")
        self._clear_frame(self.bio_body)
        ctk.CTkLabel(
            self.bio_body,
            text="Running ArcFace biometric verification...",
            font=ctk.CTkFont(size=14, weight="bold"),
            text_color=ACCENT_BLUE,
        ).pack(pady=30)
        threading.Thread(target=self._run_face_match, daemon=True).start()

    def _run_face_match(self):
        try:
            res = verify_live_against_document(self.doc_path, self.selfie_path)
            is_live = res.get("is_live")
            verified = bool(res.get("is_match")) and is_live is True
            distance = float(res.get("distance", 1.0))
            confidence = float(res.get("similarity_score", 0.0))
            status = "pass" if verified else "warn" if is_live is None and res.get("is_match") else "fail"

            self.set_step_status("biometrics", status)
            self.after(0, lambda: self._render_biometrics(verified, confidence, distance, is_live))
        except Exception as e:
            self.set_step_status("biometrics", "fail")
            self.after(
                0, lambda err=str(e): self._render_error(self.bio_body, "Face Verification Error", err)
            )

    def _render_biometrics(self, verified: bool, confidence: float, distance: float, is_live: bool | None = True):
        self._clear_frame(self.bio_body)

        comp = ctk.CTkFrame(
            self.bio_body,
            fg_color=BG_CARD,
            corner_radius=12,
            border_width=1,
            border_color=BORDER_SUBTLE,
        )
        comp.pack(fill="x", pady=8)

        img_row = ctk.CTkFrame(comp, fg_color="transparent")
        img_row.pack(pady=16)

        for title, path in [("Document Image", self.doc_path), ("Live Selfie", self.selfie_path)]:
            col = ctk.CTkFrame(img_row, fg_color="transparent")
            col.pack(side="left", padx=20)
            ctk.CTkLabel(
                col, text=title, text_color=TEXT_MUTED, font=ctk.CTkFont(size=12, weight="bold")
            ).pack(pady=(0, 6))
            im = Image.open(path)
            im.thumbnail((220, 220))
            ctk_im = ctk.CTkImage(light_image=im, dark_image=im, size=im.size)
            lbl = ctk.CTkLabel(col, image=ctk_im, text="")
            lbl.image = ctk_im
            lbl.pack()

        verdict_txt = "IDENTITY VERIFIED" if verified else "LIVENESS NOT VERIFIED" if is_live is None else "BIOMETRIC MISMATCH"
        self._add_status_row(
            self.bio_body,
            verdict_txt,
            verified if is_live is not None else None,
            f"ArcFace Similarity: {confidence:.1f}%  |  Cosine Distance: {distance:.3f}  |  Liveness: {'Live' if is_live is True else 'Spoof detected' if is_live is False else 'Unavailable'}",
        )

        ctk.CTkButton(
            self.bio_body,
            text="Retake Selfie",
            height=38,
            corner_radius=8,
            fg_color=BG_CARD,
            hover_color=BORDER_SUBTLE,
            command=self._open_camera_popup,
        ).pack(pady=14)

    def _render_biometrics_skipped(self):
        self._clear_frame(self.bio_body)
        self._add_status_row(
            self.bio_body,
            "Live Face Match Skipped",
            None,
            "Document validation failed. Face matching is unavailable for this passport result.",
        )



