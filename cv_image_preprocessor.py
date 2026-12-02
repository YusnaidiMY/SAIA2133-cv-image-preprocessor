import os
from pathlib import Path
import cv2
import numpy as np
from PIL import Image, ImageOps

SUPPORTED_EXTS = {".jpg", ".jpeg", ".png", ".bmp", ".webp", ".tiff"}


def resize_with_letterbox(img: np.ndarray, target_w: int, target_h: int, pad_color=(114, 114, 114)) -> np.ndarray:
    """Resize image while preserving aspect ratio, padding remaining space."""
    h, w = img.shape[:2]
    scale = min(target_w / w, target_h / h)
    new_w, new_h = int(round(w * scale)), int(round(h * scale))

    resized = cv2.resize(img, (new_w, new_h), interpolation=cv2.INTER_AREA if scale < 1 else cv2.INTER_CUBIC)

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


def apply_color_conversion(img_bgr: np.ndarray, conv_choice: str, threshold_val: int = 127) -> np.ndarray:
    """Apply the selected color/type conversion."""
    if conv_choice == "1":
        return img_bgr
    elif conv_choice == "2":
        return cv2.cvtColor(img_bgr, cv2.COLOR_BGR2GRAY) if len(img_bgr.shape) == 3 else img_bgr
    elif conv_choice == "3":
        if len(img_bgr.shape) == 2:
            return cv2.cvtColor(img_bgr, cv2.COLOR_GRAY2BGR)
        gray = cv2.cvtColor(img_bgr, cv2.COLOR_BGR2GRAY)
        return cv2.cvtColor(gray, cv2.COLOR_GRAY2BGR)
    elif conv_choice == "4":
        gray = cv2.cvtColor(img_bgr, cv2.COLOR_BGR2GRAY) if len(img_bgr.shape) == 3 else img_bgr
        _, binary = cv2.threshold(gray, 0, 255, cv2.THRESH_BINARY + cv2.THRESH_OTSU)
        return binary
    elif conv_choice == "5":
        gray = cv2.cvtColor(img_bgr, cv2.COLOR_BGR2GRAY) if len(img_bgr.shape) == 3 else img_bgr
        _, binary = cv2.threshold(gray, threshold_val, 255, cv2.THRESH_BINARY)
        return binary
    elif conv_choice == "6":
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
    """Encode image in memory and write via Python Path so errors never fail silently."""
    params = [cv2.IMWRITE_JPEG_QUALITY, 95] if out_ext == ".jpg" else []
    ok, buf = cv2.imencode(out_ext, img, params)
    if not ok:
        raise RuntimeError(f"Failed to encode image as {out_ext}")

    out_path.write_bytes(buf.tobytes())

    if not out_path.exists() or out_path.stat().st_size == 0:
        raise PermissionError(f"File was not created on disk: {out_path}")


def main():
    print("=" * 60)
    print("  SAIA 2133 — Computer Vision Image Resizer & Converter")
    print("=" * 60)

    # 1. Input & Output Folders (resolve to full absolute paths)
    raw_in = input("\nEnter INPUT folder path (raw smartphone images): ").strip().strip('"')
    if not raw_in:
        print("[ERROR] Input folder path cannot be empty.")
        return

    input_dir = Path(raw_in).expanduser().resolve()
    if not input_dir.exists() or not input_dir.is_dir():
        print(f"[ERROR] Folder not found: {input_dir}")
        return

    default_out = input_dir.parent / f"{input_dir.name}_processed"
    out_input = input(f"Enter OUTPUT folder path [Press Enter for '{default_out}']: ").strip().strip('"')
    output_dir = Path(out_input).expanduser().resolve() if out_input else default_out

    try:
        output_dir.mkdir(parents=True, exist_ok=True)
        # Verify write permission immediately with a tiny test file
        test_file = output_dir / ".write_test.tmp"
        test_file.write_text("ok", encoding="utf-8")
        test_file.unlink()
    except (FileNotFoundError, PermissionError, OSError) as e:
        print(f"\n[ERROR] Windows blocked writing files into: {output_dir}")
        print("Fix 1: Re-run and enter an output folder outside Documents (e.g., C:\\CV_Output)")
        print("Fix 2: Allow python.exe in Windows Security -> Ransomware protection -> Controlled folder access.")
        print(f"System details: {e}")
        return

    # 2. Resize Selection
    print("\n--- Step 1: Select Target Image Size ---")
    print("  1. 640 x 640   (Standard YOLO Object Detection)")
    print("  2. 224 x 224   (Standard CNN Classification: ResNet/MobileNet)")
    print("  3. 1024 px     (Longest edge, preserves aspect ratio)")
    print("  4. Custom WxH  (Enter your own Width and Height)")
    print("  5. Custom Max  (Enter your own Longest Edge in pixels)")
    print("  6. No Resize   (Keep original dimensions)")
    size_choice = input("Choose size option (1-6): ").strip()

    target_w = target_h = max_edge = None
    resize_mode = "stretch"

    try:
        if size_choice == "1":
            target_w, target_h = 640, 640
        elif size_choice == "2":
            target_w, target_h = 224, 224
        elif size_choice == "3":
            max_edge = 1024
        elif size_choice == "4":
            target_w = int(input("  Enter target Width (px): "))
            target_h = int(input("  Enter target Height (px): "))
        elif size_choice == "5":
            max_edge = int(input("  Enter target Longest Edge (px): "))
        elif size_choice != "6":
            print("[ERROR] Invalid size option.")
            return
    except ValueError:
        print("[ERROR] Please enter valid integer pixel dimensions.")
        return

    if target_w and target_h:
        print("\n--- Step 1b: Select Aspect Ratio Handling ---")
        print("  1. Letterbox / Pad (Preserves aspect ratio, adds gray borders — best for YOLO)")
        print("  2. Direct Stretch  (Forces exact WxH — common for basic classification)")
        mode_choice = input("Choose mode (1-2): ").strip()
        resize_mode = "letterbox" if mode_choice == "1" else "stretch"

    # 3. Color / Type Conversion Selection
    print("\n--- Step 2: Select Color / Image Type Conversion ---")
    print("  1. Keep Original (RGB Color)")
    print("  2. Color -> Grayscale (1-channel)")
    print("  3. Grayscale -> Color (3-channel RGB)")
    print("  4. Color/Grayscale -> Binary (Otsu's Automatic Threshold)")
    print("  5. Color/Grayscale -> Binary (Manual Fixed Threshold)")
    print("  6. Binary -> Grayscale (8-bit single-channel)")
    conv_choice = input("Choose conversion option (1-6): ").strip()
    if conv_choice not in {"1", "2", "3", "4", "5", "6"}:
        print("[ERROR] Invalid conversion option.")
        return

    threshold_val = 127
    if conv_choice == "5":
        try:
            threshold_val = int(input("  Enter threshold value (0-255, default 127): ") or 127)
        except ValueError:
            print("[ERROR] Threshold must be an integer between 0 and 255.")
            return

    # 4. Output Format
    print("\n--- Step 3: Select Output File Format ---")
    print("  1. JPEG (.jpg) — smaller file size, standard for datasets")
    print("  2. PNG  (.png) — lossless, best for binary masks")
    fmt_choice = input("Choose format (1-2, default 1): ").strip()
    out_ext = ".png" if fmt_choice == "2" else ".jpg"

    # 5. Process Images
    image_files = [p for p in sorted(input_dir.iterdir()) if p.suffix.lower() in SUPPORTED_EXTS]
    if not image_files:
        print(f"\n[WARN] No supported images found in {input_dir}")
        return

    print(f"\nProcessing {len(image_files)} images...")
    success_count = 0

    for idx, img_path in enumerate(image_files, start=1):
        try:
            img = load_image_fix_exif(img_path)

            if max_edge:
                img = resize_longest_edge(img, max_edge)
            elif target_w and target_h:
                if resize_mode == "letterbox":
                    img = resize_with_letterbox(img, target_w, target_h)
                else:
                    interp = cv2.INTER_AREA if (target_w < img.shape[1]) else cv2.INTER_CUBIC
                    img = cv2.resize(img, (target_w, target_h), interpolation=interp)

            img = apply_color_conversion(img, conv_choice, threshold_val)

            out_path = output_dir / f"{img_path.stem}{out_ext}"
            save_image_verified(img, out_path, out_ext)

            success_count += 1
            if idx % 25 == 0 or idx == len(image_files):
                print(f"  [{idx}/{len(image_files)}] Processed: {out_path.name}")

        except Exception as e:
            print(f"  [ERROR] Failed on {img_path.name}: {e}")

    print("\n" + "=" * 60)
    print(f"Done! Successfully processed {success_count}/{len(image_files)} images.")
    print(f"Saved to: {output_dir.resolve()}")
    print("=" * 60)


if __name__ == "__main__":
    main()