import os
import sys
import threading
import subprocess
from pathlib import Path
import tkinter as tk
from tkinter import ttk, filedialog, messagebox

import cv2
import numpy as np
from PIL import Image, ImageOps

SUPPORTED_EXTS = {".jpg", ".jpeg", ".png", ".bmp", ".webp", ".tiff"}


def resize_with_letterbox(img: np.ndarray, target_w: int, target_h: int, pad_color=(114, 114, 114)) -> np.ndarray:
    """Resize image while preserving aspect ratio, padding remaining space."""
    h, w = img.shape[:2]
    scale = min(target_w / w, target_h / h)
    new_w, new_h = int(round(w * scale)), int(round(h * scale))

    interp = cv2.INTER_AREA if scale < 1 else cv2.INTER_CUBIC
    resized = cv2.resize(img, (new_w, new_h), interpolation=interp)

    dw = target_w - new_w
    dh = target_h - new_h
    top, bottom = dh // 2, dh - (dh // 2)
    left, right = dw // 2, dw - (dw // 2)

    border_val = pad_color[0] if len(img.shape) == 2 else pad_color
    return cv2.copyMakeBorder(resized, top, bottom, left, right, cv2.BORDER_CONSTANT, value=border_val)


def resize_longest_edge(img: np.ndarray, max_edge: int) -> np.ndarray:
    """Scale image so its longest side equals max_edge, preserving aspect ratio."""
    h, w = img.shape[:2]
    scale = max_edge / max(h, w)
    new_w, new_h = int(round(w * scale)), int(round(h * scale))
    interp = cv2.INTER_AREA if scale < 1 else cv2.INTER_CUBIC
    return cv2.resize(img, (new_w, new_h), interpolation=interp)


def apply_color_conversion(img_bgr: np.ndarray, conv_mode: str, threshold_val: int = 127) -> np.ndarray:
    """Apply the selected color/type conversion."""
    if conv_mode == "rgb":
        return img_bgr

    elif conv_mode == "gray":
        if len(img_bgr.shape) == 3:
            return cv2.cvtColor(img_bgr, cv2.COLOR_BGR2GRAY)
        return img_bgr

    elif conv_mode == "gray_to_rgb":
        if len(img_bgr.shape) == 2:
            return cv2.cvtColor(img_bgr, cv2.COLOR_GRAY2BGR)
        gray = cv2.cvtColor(img_bgr, cv2.COLOR_BGR2GRAY)
        return cv2.cvtColor(gray, cv2.COLOR_GRAY2BGR)

    elif conv_mode == "binary_otsu":
        gray = cv2.cvtColor(img_bgr, cv2.COLOR_BGR2GRAY) if len(img_bgr.shape) == 3 else img_bgr
        _, binary = cv2.threshold(gray, 0, 255, cv2.THRESH_BINARY + cv2.THRESH_OTSU)
        return binary

    elif conv_mode == "binary_manual":
        gray = cv2.cvtColor(img_bgr, cv2.COLOR_BGR2GRAY) if len(img_bgr.shape) == 3 else img_bgr
        _, binary = cv2.threshold(gray, threshold_val, 255, cv2.THRESH_BINARY)
        return binary

    elif conv_mode == "binary_to_gray":
        gray = cv2.cvtColor(img_bgr, cv2.COLOR_BGR2GRAY) if len(img_bgr.shape) == 3 else img_bgr
        return gray.astype(np.uint8)

    return img_bgr


def load_image_fix_exif(img_path: Path) -> np.ndarray:
    """Load smartphone image via Pillow to fix EXIF orientation, then convert to OpenCV BGR."""
    with Image.open(img_path) as pil_img:
        pil_img = ImageOps.exif_transpose(pil_img)
        if pil_img.mode == "L":
            return np.array(pil_img)
        pil_rgb = pil_img.convert("RGB")
        return cv2.cvtColor(np.array(pil_rgb), cv2.COLOR_RGB2BGR)


def save_image_verified(img: np.ndarray, out_path: Path, out_ext: str) -> None:
    """Encode image in memory and write via Python Path so disk blocks never fail silently."""
    params = [cv2.IMWRITE_JPEG_QUALITY, 95] if out_ext == ".jpg" else []
    ok, buf = cv2.imencode(out_ext, img, params)
    if not ok:
        raise RuntimeError(f"Failed to encode image as {out_ext}")

    out_path.write_bytes(buf.tobytes())

    if not out_path.exists() or out_path.stat().st_size == 0:
        raise PermissionError(f"File was not created on disk: {out_path}")


class ImagePreprocessorApp:
    def __init__(self, root: tk.Tk):
        self.root = root
        self.root.title("SAIA 2133 — Computer Vision Image Resizer & Converter")
        self.root.geometry("670x700")
        self.root.minsize(630, 660)

        self.is_running = False
        self._build_ui()
        self._update_control_states()

    def _build_ui(self):
        style = ttk.Style()
        try:
            style.theme_use("clam")
        except Exception:
            pass

        style.configure("Header.TLabel", font=("Segoe UI", 13, "bold"), foreground="#1B365D")
        style.configure("SubHeader.TLabel", font=("Segoe UI", 9), foreground="#475569")
        style.configure("TLabelframe.Label", font=("Segoe UI", 10, "bold"), foreground="#1B365D")
        style.configure("Primary.TButton", font=("Segoe UI", 10, "bold"), padding=6)

        container = ttk.Frame(self.root, padding=14)
        container.pack(fill=tk.BOTH, expand=True)

        ttk.Label(
            container,
            text="SAIA 2133 — Computer Vision Image Preprocessor",
            style="Header.TLabel"
        ).pack(anchor=tk.W)
        ttk.Label(
            container,
            text="Batch resize & convert high-resolution smartphone datasets with automatic EXIF orientation fix.",
            style="SubHeader.TLabel"
        ).pack(anchor=tk.W, pady=(0, 10))

        # 1. Folders Frame
        folder_frame = ttk.LabelFrame(container, text="1. Input & Output Folders", padding=10)
        folder_frame.pack(fill=tk.X, pady=(0, 8))
        folder_frame.columnconfigure(1, weight=1)

        ttk.Label(folder_frame, text="Input Folder:").grid(row=0, column=0, sticky=tk.W, pady=3)
        self.input_var = tk.StringVar()
        ttk.Entry(folder_frame, textvariable=self.input_var).grid(row=0, column=1, sticky=tk.EW, padx=6, pady=3)
        ttk.Button(folder_frame, text="Browse...", command=self._browse_input).grid(row=0, column=2, pady=3)

        ttk.Label(folder_frame, text="Output Folder:").grid(row=1, column=0, sticky=tk.W, pady=3)
        self.output_var = tk.StringVar()
        ttk.Entry(folder_frame, textvariable=self.output_var).grid(row=1, column=1, sticky=tk.EW, padx=6, pady=3)
        ttk.Button(folder_frame, text="Browse...", command=self._browse_output).grid(row=1, column=2, pady=3)

        # 2. Target Size Frame
        size_frame = ttk.LabelFrame(container, text="2. Target Image Resolution", padding=10)
        size_frame.pack(fill=tk.X, pady=(0, 8))

        self.size_mode_var = tk.StringVar(value="640x640")
        size_options = [
            ("640 x 640 px  (Standard YOLO Object Detection)", "640x640"),
            ("224 x 224 px  (Standard CNN Classification: ResNet / MobileNet)", "224x224"),
            ("1024 px Longest Edge  (Preserves aspect ratio, high detail)", "1024_edge"),
            ("Custom Width x Height (px):", "custom_wh"),
            ("Custom Longest Edge (px):", "custom_edge"),
            ("No Resize  (Keep original smartphone dimensions)", "none"),
        ]

        for idx, (label, val) in enumerate(size_options):
            rb = ttk.Radiobutton(
                size_frame,
                text=label,
                variable=self.size_mode_var,
                value=val,
                command=self._update_control_states
            )
            rb.grid(row=idx, column=0, sticky=tk.W, pady=2)

        wh_box = ttk.Frame(size_frame)
        wh_box.grid(row=3, column=1, sticky=tk.W, padx=10)
        ttk.Label(wh_box, text="W:").pack(side=tk.LEFT)
        self.custom_w_var = tk.StringVar(value="512")
        self.entry_w = ttk.Entry(wh_box, textvariable=self.custom_w_var, width=6)
        self.entry_w.pack(side=tk.LEFT, padx=(2, 8))
        ttk.Label(wh_box, text="H:").pack(side=tk.LEFT)
        self.custom_h_var = tk.StringVar(value="512")
        self.entry_h = ttk.Entry(wh_box, textvariable=self.custom_h_var, width=6)
        self.entry_h.pack(side=tk.LEFT, padx=2)

        edge_box = ttk.Frame(size_frame)
        edge_box.grid(row=4, column=1, sticky=tk.W, padx=10)
        ttk.Label(edge_box, text="Max px:").pack(side=tk.LEFT)
        self.custom_edge_var = tk.StringVar(value="800")
        self.entry_edge = ttk.Entry(edge_box, textvariable=self.custom_edge_var, width=7)
        self.entry_edge.pack(side=tk.LEFT, padx=4)

        aspect_box = ttk.Frame(size_frame)
        aspect_box.grid(row=6, column=0, columnspan=2, sticky=tk.W, pady=(6, 0))
        ttk.Label(aspect_box, text="Aspect Ratio Mode (for W x H):", font=("Segoe UI", 9, "bold")).pack(side=tk.LEFT, padx=(0, 8))
        self.aspect_var = tk.StringVar(value="letterbox")
        self.rb_letterbox = ttk.Radiobutton(
            aspect_box, text="Letterbox / Gray Pad (Recommended)", variable=self.aspect_var, value="letterbox"
        )
        self.rb_letterbox.pack(side=tk.LEFT, padx=(0, 10))
        self.rb_stretch = ttk.Radiobutton(
            aspect_box, text="Direct Stretch", variable=self.aspect_var, value="stretch"
        )
        self.rb_stretch.pack(side=tk.LEFT)

        # 3. Color Conversion & Output Format Frame
        conv_frame = ttk.LabelFrame(container, text="3. Color Space Conversion & File Format", padding=10)
        conv_frame.pack(fill=tk.X, pady=(0, 8))
        conv_frame.columnconfigure(1, weight=1)

        ttk.Label(conv_frame, text="Color Conversion:").grid(row=0, column=0, sticky=tk.W, pady=3)
        self.conv_var = tk.StringVar(value="Keep Original (RGB Color)")
        self.conv_map = {
            "Keep Original (RGB Color)": "rgb",
            "Color -> Grayscale (1-Channel)": "gray",
            "Grayscale -> Color (3-Channel RGB)": "gray_to_rgb",
            "Color/Grayscale -> Binary (Otsu Automatic Threshold)": "binary_otsu",
            "Color/Grayscale -> Binary (Manual Fixed Threshold)": "binary_manual",
            "Binary -> Grayscale (8-Bit Single Channel)": "binary_to_gray",
        }
        self.conv_combo = ttk.Combobox(
            conv_frame,
            textvariable=self.conv_var,
            values=list(self.conv_map.keys()),
            state="readonly"
        )
        self.conv_combo.grid(row=0, column=1, sticky=tk.EW, padx=6, pady=3)
        self.conv_combo.bind("<<ComboboxSelected>>", lambda e: self._update_control_states())

        ttk.Label(conv_frame, text="Manual Threshold (0–255):").grid(row=1, column=0, sticky=tk.W, pady=3)
        thresh_box = ttk.Frame(conv_frame)
        thresh_box.grid(row=1, column=1, sticky=tk.W, padx=6, pady=3)
        self.thresh_var = tk.IntVar(value=127)
        self.thresh_scale = ttk.Scale(
            thresh_box, from_=0, to=255, orient=tk.HORIZONTAL, length=200,
            command=lambda v: self.thresh_var.set(int(float(v)))
        )
        self.thresh_scale.set(127)
        self.thresh_scale.pack(side=tk.LEFT)
        self.thresh_spin = ttk.Spinbox(thresh_box, from_=0, to=255, textvariable=self.thresh_var, width=5)
        self.thresh_spin.pack(side=tk.LEFT, padx=8)

        ttk.Label(conv_frame, text="Output File Format:").grid(row=2, column=0, sticky=tk.W, pady=3)
        fmt_box = ttk.Frame(conv_frame)
        fmt_box.grid(row=2, column=1, sticky=tk.W, padx=6, pady=3)
        self.fmt_var = tk.StringVar(value=".jpg")
        ttk.Radiobutton(fmt_box, text="JPEG (.jpg — compact, standard)", variable=self.fmt_var, value=".jpg").pack(side=tk.LEFT, padx=(0, 14))
        ttk.Radiobutton(fmt_box, text="PNG (.png — lossless, best for binary)", variable=self.fmt_var, value=".png").pack(side=tk.LEFT)

        # 4. Action Buttons & Progress
        btn_frame = ttk.Frame(container)
        btn_frame.pack(fill=tk.X, pady=(4, 6))

        self.run_btn = ttk.Button(
            btn_frame,
            text="Start Batch Processing",
            style="Primary.TButton",
            command=self._start_processing
        )
        self.run_btn.pack(side=tk.LEFT, fill=tk.X, expand=True, padx=(0, 6))

        self.open_out_btn = ttk.Button(
            btn_frame,
            text="Open Output Folder",
            command=self._open_output_folder,
            state=tk.DISABLED
        )
        self.open_out_btn.pack(side=tk.RIGHT)

        self.progress_var = tk.DoubleVar(value=0.0)
        self.progress_bar = ttk.Progressbar(container, variable=self.progress_var, maximum=100)
        self.progress_bar.pack(fill=tk.X, pady=(0, 4))

        self.status_var = tk.StringVar(value="Ready. Select your raw smartphone image folder to begin.")
        ttk.Label(container, textvariable=self.status_var, font=("Segoe UI", 9, "bold"), foreground="#0F766E").pack(anchor=tk.W, pady=(0, 4))

        self.log_text = tk.Text(container, height=7, font=("Consolas", 9), state=tk.DISABLED, bg="#F8FAFC")
        self.log_text.pack(fill=tk.BOTH, expand=True)

    def _update_control_states(self):
        smode = self.size_mode_var.get()
        self.entry_w.config(state=tk.NORMAL if smode == "custom_wh" else tk.DISABLED)
        self.entry_h.config(state=tk.NORMAL if smode == "custom_wh" else tk.DISABLED)
        self.entry_edge.config(state=tk.NORMAL if smode == "custom_edge" else tk.DISABLED)

        is_wh = smode in {"640x640", "224x224", "custom_wh"}
        self.rb_letterbox.config(state=tk.NORMAL if is_wh else tk.DISABLED)
        self.rb_stretch.config(state=tk.NORMAL if is_wh else tk.DISABLED)

        cmode = self.conv_map.get(self.conv_var.get(), "rgb")
        is_manual = (cmode == "binary_manual")
        self.thresh_scale.config(state=tk.NORMAL if is_manual else tk.DISABLED)
        self.thresh_spin.config(state=tk.NORMAL if is_manual else tk.DISABLED)

    def _browse_input(self):
        folder = filedialog.askdirectory(title="Select Folder Containing Raw Smartphone Images")
        if folder:
            self.input_var.set(folder)
            p = Path(folder)
            self.output_var.set(str(p.parent / f"{p.name}_processed"))

    def _browse_output(self):
        folder = filedialog.askdirectory(title="Select Output Folder")
        if folder:
            self.output_var.set(folder)

    def _open_output_folder(self):
        out_path = self.output_var.get().strip()
        if out_path and os.path.isdir(out_path):
            if sys.platform == "win32":
                os.startfile(out_path)
            elif sys.platform == "darwin":
                subprocess.run(["open", out_path])
            else:
                subprocess.run(["xdg-open", out_path])

    def _log(self, msg: str):
        self.log_text.config(state=tk.NORMAL)
        self.log_text.insert(tk.END, msg + "\n")
        self.log_text.see(tk.END)
        self.log_text.config(state=tk.DISABLED)

    def _start_processing(self):
        if self.is_running:
            return

        in_str = self.input_var.get().strip()
        out_str = self.output_var.get().strip()
        if not in_str:
            messagebox.showwarning("Missing Input Folder", "Please select an Input Folder first.")
            return

        input_dir = Path(in_str).expanduser().resolve()
        if not input_dir.is_dir():
            messagebox.showerror("Invalid Folder", f"Input folder does not exist:\n{input_dir}")
            return

        output_dir = Path(out_str).expanduser().resolve() if out_str else (input_dir.parent / f"{input_dir.name}_processed")
        self.output_var.set(str(output_dir))

        smode = self.size_mode_var.get()
        target_w = target_h = max_edge = None
        try:
            if smode == "640x640":
                target_w, target_h = 640, 640
            elif smode == "224x224":
                target_w, target_h = 224, 224
            elif smode == "1024_edge":
                max_edge = 1024
            elif smode == "custom_wh":
                target_w = int(self.custom_w_var.get())
                target_h = int(self.custom_h_var.get())
                if target_w <= 0 or target_h <= 0:
                    raise ValueError
            elif smode == "custom_edge":
                max_edge = int(self.custom_edge_var.get())
                if max_edge <= 0:
                    raise ValueError
        except ValueError:
            messagebox.showerror("Invalid Dimensions", "Please enter valid positive integer pixel dimensions.")
            return

        image_files = [p for p in sorted(input_dir.iterdir()) if p.suffix.lower() in SUPPORTED_EXTS]
        if not image_files:
            messagebox.showwarning("No Images Found", f"No supported images (.jpg, .png, etc.) found in:\n{input_dir}")
            return

        # Verify write permissions immediately before processing
        try:
            output_dir.mkdir(parents=True, exist_ok=True)
            test_file = output_dir / ".write_test.tmp"
            test_file.write_text("ok", encoding="utf-8")
            test_file.unlink()
        except (FileNotFoundError, PermissionError, OSError) as e:
            messagebox.showerror(
                "Output Folder Write Blocked",
                f"Cannot write files into:\n{output_dir}\n\n"
                "Tip: Choose an output folder outside Documents (such as C:\\CV_Output or Desktop), "
                f"or allow this app in Windows Security -> Ransomware Protection.\n\nDetails: {e}"
            )
            return

        aspect_mode = self.aspect_var.get()
        conv_mode = self.conv_map[self.conv_var.get()]
        thresh_val = int(self.thresh_var.get())
        out_ext = self.fmt_var.get()

        self.is_running = True
        self.run_btn.config(state=tk.DISABLED)
        self.open_out_btn.config(state=tk.DISABLED)
        self.progress_var.set(0)
        self.log_text.config(state=tk.NORMAL)
        self.log_text.delete("1.0", tk.END)
        self.log_text.config(state=tk.DISABLED)

        self._log(f"Found {len(image_files)} images in: {input_dir}")
        self._log(f"Output directory: {output_dir}")

        worker = threading.Thread(
            target=self._process_worker,
            args=(image_files, output_dir, target_w, target_h, max_edge, aspect_mode, conv_mode, thresh_val, out_ext),
            daemon=True
        )
        worker.start()

    def _process_worker(self, image_files, output_dir, target_w, target_h, max_edge, aspect_mode, conv_mode, thresh_val, out_ext):
        total = len(image_files)
        success = 0

        for idx, img_path in enumerate(image_files, start=1):
            try:
                img = load_image_fix_exif(img_path)

                if max_edge:
                    img = resize_longest_edge(img, max_edge)
                elif target_w and target_h:
                    if aspect_mode == "letterbox":
                        img = resize_with_letterbox(img, target_w, target_h)
                    else:
                        interp = cv2.INTER_AREA if (target_w < img.shape[1]) else cv2.INTER_CUBIC
                        img = cv2.resize(img, (target_w, target_h), interpolation=interp)

                img = apply_color_conversion(img, conv_mode, threshold_val=thresh_val)

                out_path = output_dir / f"{img_path.stem}{out_ext}"
                save_image_verified(img, out_path, out_ext)

                success += 1
                if idx % 10 == 0 or idx == total:
                    self.root.after(0, self._log, f"[{idx}/{total}] Processed: {out_path.name}")
            except Exception as e:
                self.root.after(0, self._log, f"[ERROR] {img_path.name}: {e}")

            pct = (idx / total) * 100
            self.root.after(0, self.progress_var.set, pct)
            self.root.after(0, self.status_var.set, f"Processing {idx} of {total} images...")

        self.root.after(0, self._finish_processing, success, total)

    def _finish_processing(self, success: int, total: int):
        self.is_running = False
        self.run_btn.config(state=tk.NORMAL)
        self.open_out_btn.config(state=tk.NORMAL)
        self.status_var.set(f"Complete! Successfully processed {success}/{total} images.")
        self._log("-" * 55)
        self._log(f"Done! {success}/{total} images saved successfully.")
        messagebox.showinfo("Batch Processing Complete", f"Successfully processed {success} of {total} images!")


def main():
    root = tk.Tk()
    app = ImagePreprocessorApp(root)
    root.mainloop()


if __name__ == "__main__":
    main()
