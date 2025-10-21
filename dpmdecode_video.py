import argparse
import os
import tempfile
import time
import uuid

import cv2
import numpy as np
from dynamsoft_barcode_reader_bundle import CaptureVisionRouter
from dynamsoft_barcode_reader_bundle import LicenseManager

# License key (keep as provided)
LICENSE_KEY = "t0083YQEAADyL3m8vkrH4hXlVui4FTraxb9H189nMyAwiRZbHl/Qccm+uMu3uGvyEhW8xIKnQz1vR6FhRMPr6mSi5t8J7NSX075vK+2bJlKjoDuteSbg="

TEMPLATES = [
    "ReadBarcodes_ReadRateFirst",
    "ReadBarcodes_Balance",
    "ReadBarcodes_Default",
]


def preprocess_frame(frame):
    """
    Returns list of (name, image) preprocessing variants for a single BGR frame.
    """
    gray = cv2.cvtColor(frame, cv2.COLOR_BGR2GRAY)

    results = []

    # CLAHE
    clahe = cv2.createCLAHE(clipLimit=3.0, tileGridSize=(8, 8))
    enhanced = clahe.apply(gray)
    results.append(("CLAHE", enhanced))

    # Bilateral + CLAHE
    bilateral = cv2.bilateralFilter(gray, 9, 75, 75)
    enhanced_bilateral = clahe.apply(bilateral)
    results.append(("Bilateral+CLAHE", enhanced_bilateral))

    # Morphological close
    kernel = np.ones((3, 3), np.uint8)
    morph = cv2.morphologyEx(enhanced, cv2.MORPH_CLOSE, kernel)
    results.append(("Morphological", morph))

    # Adaptive threshold
    adaptive = cv2.adaptiveThreshold(
        enhanced, 255, cv2.ADAPTIVE_THRESH_GAUSSIAN_C, cv2.THRESH_BINARY, 11, 2
    )
    results.append(("Adaptive Threshold", adaptive))

    # Otsu
    _, otsu = cv2.threshold(enhanced, 0, 255, cv2.THRESH_BINARY + cv2.THRESH_OTSU)
    results.append(("Otsu", otsu))

    # Adaptive inverted
    adaptive_inv = cv2.adaptiveThreshold(
        enhanced, 255, cv2.ADAPTIVE_THRESH_GAUSSIAN_C, cv2.THRESH_BINARY_INV, 11, 2
    )
    results.append(("Adaptive Inverted", adaptive_inv))

    # Sharpen
    kernel_sharp = np.array([[-1, -1, -1], [-1, 9, -1], [-1, -1, -1]])
    sharpened = cv2.filter2D(enhanced, -1, kernel_sharp)
    results.append(("Sharpened", sharpened))

    # Unsharp masking
    gaussian = cv2.GaussianBlur(enhanced, (0, 0), 2.0)
    unsharp = cv2.addWeighted(enhanced, 1.5, gaussian, -0.5, 0)
    results.append(("Unsharp Mask", unsharp))

    return results


def try_read_barcode_from_file(cvr, image_path, template):
    """
    Attempt to read barcodes from an image file using CaptureVisionRouter and a template.
    Returns a list of items or None.
    """
    try:
        result = cvr.capture(image_path, template)
        barcode_result = result.get_decoded_barcodes_result()
        if barcode_result:
            items = barcode_result.get_items()
            if items and len(items) > 0:
                return items
    except Exception:
        pass
    return None


def save_temp_image(img):
    """
    Save img (grayscale or BGR) to a temporary PNG file and return the path.
    Caller must remove file after use.
    """
    fd, path = tempfile.mkstemp(suffix=".png", prefix="dpmframe_")
    os.close(fd)
    # If image is single-channel, cv2.imwrite handles it
    cv2.imwrite(path, img)
    return path


def main():
    parser = argparse.ArgumentParser(description="Decode barcodes from video stream (camera or file).")
    parser.add_argument("--source", "-s", default="0", help="Video source. Default 0 (camera). Use file path for video file.")
    parser.add_argument("--skip-frames", "-k", type=int, default=0, help="Skip N frames between processing (0 = process every frame).")
    parser.add_argument("--show", action="store_true", help="Show video window with detection notifications. (deprecated: default enabled)")
    args = parser.parse_args()

    # Make preview shown by default
    show_preview = True

    # Initialize license
    err_code, err_msg = LicenseManager.init_license(LICENSE_KEY)
    if err_code != 0:
        print(f"License error code: {err_code}")
        print(f"License error message: {err_msg}")
        return

    cvr = CaptureVisionRouter()

    # Choose capture source
    source = args.source
    try:
        src_index = int(source)
    except ValueError:
        src_index = source

    cap = cv2.VideoCapture(src_index)
    if not cap.isOpened():
        print(f"Failed to open video source: {source}")
        return

    frame_idx = 0
    found_any = False
    last_print = 0.0
    detected_texts = []  # keep a small rolling list for overlay

    try:
        while True:
            ret, frame = cap.read()
            if not ret:
                break

            if args.skip_frames and (frame_idx % (args.skip_frames + 1) != 0):
                frame_idx += 1
                continue

            found = False
            found_texts_this_frame = []

            # Try original frame first
            temp_orig = save_temp_image(frame)
            for template in TEMPLATES:
                items = try_read_barcode_from_file(cvr, temp_orig, template)
                if items:
                    found = True
                    found_any = True
                    now = time.time()
                    if now - last_print > 0.05:
                        print(f"[Frame {frame_idx}] Detected {len(items)} barcode(s) using template {template}")
                        for i, item in enumerate(items, 1):
                            txt = item.get_text()
                            print(f"  Barcode {i}: Format={item.get_format_string()} Value={txt}")
                            found_texts_this_frame.append(f"{item.get_format_string()}: {txt}")
                        last_print = now
                    break
            try:
                os.remove(temp_orig)
            except Exception:
                pass

            # If not found, try preprocess variants
            if not found:
                variants = preprocess_frame(frame)
                for name, img in variants:
                    temp_file = save_temp_image(img)
                    for template in TEMPLATES:
                        items = try_read_barcode_from_file(cvr, temp_file, template)
                        if items:
                            found = True
                            found_any = True
                            now = time.time()
                            if now - last_print > 0.05:
                                print(f"[Frame {frame_idx}] Detected {len(items)} barcode(s) using {name} + {template}")
                                for i, item in enumerate(items, 1):
                                    txt = item.get_text()
                                    print(f"  Barcode {i}: Format={item.get_format_string()} Value={txt}")
                                    found_texts_this_frame.append(f"{item.get_format_string()}: {txt}")
                                last_print = now
                            break
                    try:
                        os.remove(temp_file)
                    except Exception:
                        pass
                    if found:
                        break

            # maintain small rolling overlay of recent detections
            if found_texts_this_frame:
                detected_texts = (found_texts_this_frame + detected_texts)[:5]

            if show_preview:
                display = frame.copy()
                status_text = "Detected" if found else "Scanning..."
                color = (0, 255, 0) if found else (0, 255, 255)
                cv2.putText(display, status_text, (10, 30), cv2.FONT_HERSHEY_SIMPLEX, 1.0, color, 2)

                # draw overlay of recent detected texts
                y = 60
                for t in detected_texts:
                    cv2.putText(display, t, (10, y), cv2.FONT_HERSHEY_SIMPLEX, 0.6, (200, 200, 200), 2)
                    y += 22

                cv2.imshow("DPM Barcode Scanner - press q to quit", display)
                key = cv2.waitKey(1) & 0xFF
                if key == ord("q"):
                    break

            frame_idx += 1

    finally:
        cap.release()
        cv2.destroyAllWindows()

    if not found_any:
        print("No DataMatrix or barcodes found in stream.")


if __name__ == "__main__":
    main()