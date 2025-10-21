import os
import cv2
import numpy as np
import time
from PIL import Image
from ultralytics import YOLO
from pyzbar import pyzbar
from pyzbar.pyzbar import ZBarSymbol
from qreader import QReader

# Global timing storage
timing_data = {
    'tiling_time': 0,
    'detection_analysis_time': 0,
    'cropping_time': 0,
    'decoding_time': 0,
    'unblur_times': [],
    'yolo_detection_times': [],
    'qreader_decode_times': [],
    'total_time': 0
}

def tile_with_overlap(image_path, output_dir,
                     slice_width=1280, slice_height=960,
                     overlap_width_ratio=0.2, overlap_height_ratio=0.2):
    start_time = time.time()
    
    os.makedirs(output_dir, exist_ok=True)

    image = Image.open(image_path).convert("RGB")
    img_w, img_h = image.size
    
    print(f"Original image size: {img_w}x{img_h}")

    overlap_w = int(slice_width * overlap_width_ratio)
    overlap_h = int(slice_height * overlap_height_ratio)

    step_x = slice_width - overlap_w
    step_y = slice_height - overlap_h
    
    # Ensure minimum step size
    step_x = max(step_x, 1)
    step_y = max(step_y, 1)
    
    print(f"Tile size: {slice_width}x{slice_height}")
    print(f"Overlap: {overlap_w}x{overlap_h} (steps: {step_x}x{step_y})")

    tile_count = 0
    tile_positions = []
    
    # Generate regular grid positions
    y = 0
    while y < img_h:
        x = 0
        while x < img_w:
            tile_positions.append((x, y))
            x += step_x
            if x >= img_w:
                break
        y += step_y
        if y >= img_h:
            break
    
    # Add edge tiles to ensure complete coverage
    # Right edge tiles
    if img_w > slice_width:
        right_x = max(0, img_w - slice_width)
        for y in range(0, img_h, step_y):
            if (right_x, y) not in tile_positions:
                tile_positions.append((right_x, y))
    
    # Bottom edge tiles
    if img_h > slice_height:
        bottom_y = max(0, img_h - slice_height)
        for x in range(0, img_w, step_x):
            if (x, bottom_y) not in tile_positions:
                tile_positions.append((x, bottom_y))
    
    # Bottom-right corner
    if img_w > slice_width and img_h > slice_height:
        corner_pos = (max(0, img_w - slice_width), max(0, img_h - slice_height))
        if corner_pos not in tile_positions:
            tile_positions.append(corner_pos)
    
    # Remove duplicates and sort
    tile_positions = sorted(list(set(tile_positions)))
    
    print(f"Total tiles to generate: {len(tile_positions)}")
    
    for x, y in tile_positions:
        # Calculate actual crop boundaries
        x_end = min(x + slice_width, img_w)
        y_end = min(y + slice_height, img_h)
        
        actual_width = x_end - x
        actual_height = y_end - y
        
        # Skip tiles that are too small (less than 25% of desired size)
        if actual_width < slice_width * 0.25 or actual_height < slice_height * 0.25:
            print(f"Skipping tiny tile at ({x}, {y}) - size: {actual_width}x{actual_height}")
            continue
        
        box = (x, y, x_end, y_end)
        tile = image.crop(box)

        # Always pad to consistent size for YOLO
        if tile.size != (slice_width, slice_height):
            padded = Image.new("RGB", (slice_width, slice_height), (0, 0, 0))
            padded.paste(tile, (0, 0))
            tile = padded
            print(f"Padded tile {tile_count} from {actual_width}x{actual_height} to {slice_width}x{slice_height}")

        filename = f"tile_{tile_count:03d}_x{x}_y{y}.png"
        tile_path = os.path.join(output_dir, filename)
        tile.save(tile_path)
        print(f"Saved tile: {filename}")
        tile_count += 1

    elapsed_time = time.time() - start_time
    timing_data['tiling_time'] = elapsed_time
    print(f" Done! Saved {tile_count} tiles to: {os.path.abspath(output_dir)}")
    print(f" Tiling time: {elapsed_time:.4f}s ({elapsed_time*1000:.2f}ms)")
    return tile_count


# =========================
# 2. IMAGE UNBLURRING (CPU ONLY)
# =========================
def unblur_image(image):
    start_time = time.time()
    
    # CPU-based implementation
    if len(image.shape) == 3:
        gray = cv2.cvtColor(image, cv2.COLOR_BGR2GRAY)
    else:
        gray = image.copy()
    
    # Apply sharpening kernel
    sharpen_kernel = np.array([[-1,-1,-1], 
                             [-1, 9,-1], 
                             [-1,-1,-1]])
    sharpened = cv2.filter2D(gray, -1, sharpen_kernel)
    
    # Apply Gaussian blur for unsharp mask
    gaussian = cv2.GaussianBlur(gray, (9, 9), 10.0)
    unsharp_mask = cv2.addWeighted(gray, 1.5, gaussian, -0.5, 0)
    
    # Combine sharpening and unsharp mask
    combined = cv2.addWeighted(sharpened, 0.7, unsharp_mask, 0.3, 0)
    
    # Convert back to BGR if original was color
    if len(image.shape) == 3:
        combined = cv2.cvtColor(combined, cv2.COLOR_GRAY2BGR)
    
    elapsed_time = time.time() - start_time
    timing_data['unblur_times'].append(elapsed_time)
    return combined


def decode_qr_code(image):
    try:
        decoded_objects = pyzbar.decode(image, symbols=[ZBarSymbol.QRCODE])
        if decoded_objects:
            return decoded_objects, True
        
        gray = cv2.cvtColor(image, cv2.COLOR_BGR2GRAY) if len(image.shape) == 3 else image
        decoded_objects = pyzbar.decode(gray, symbols=[ZBarSymbol.QRCODE])
        if decoded_objects:
            return decoded_objects, True
            
        adaptive_thresh = cv2.adaptiveThreshold(
            gray, 255, cv2.ADAPTIVE_THRESH_GAUSSIAN_C, cv2.THRESH_BINARY, 11, 2
        )
        decoded_objects = pyzbar.decode(adaptive_thresh, symbols=[ZBarSymbol.QRCODE])
        if decoded_objects:
            return decoded_objects, True
            
        kernel = np.ones((3,3), np.uint8)
        morph = cv2.morphologyEx(gray, cv2.MORPH_CLOSE, kernel)
        decoded_objects = pyzbar.decode(morph, symbols=[ZBarSymbol.QRCODE])
        
        return decoded_objects, len(decoded_objects) > 0
        
    except Exception as e:
        print(f"Error decoding QR code: {e}")
        return [], False


def detect_and_crop_qr_yolo(image_path, model_path="best.pt", output_dir="cropped_qr_codes", tile_info=None):
    yolo_start = time.time()
    
    model = YOLO(model_path)
    image = cv2.imread(image_path)
    if image is None:
        raise FileNotFoundError(f"Image not found: {image_path}")

    # Use multiple confidence thresholds for better detection
    results = model.predict(image, conf=0.3, iou=0.5)
    
    yolo_time = time.time() - yolo_start
    timing_data['yolo_detection_times'].append(yolo_time)
    
    os.makedirs(output_dir, exist_ok=True)

    cropped_paths = []
    scale_factors = [ 1.2 ]
    detection_count = len(results[0].boxes)

    print(f"Found {detection_count} QR code(s) in {image_path} (YOLO: {yolo_time:.4f}s)")

    for i, box in enumerate(results[0].boxes):
        confidence = box.conf[0].item()
        x1, y1, x2, y2 = map(int, box.xyxy[0])
        
        # Dynamic padding based on QR code size 
        qr_width = x2 - x1
        qr_height = y2 - y1
        padding = max(10, min(qr_width, qr_height) // 10)
        
        x1 = max(0, x1 - padding)
        y1 = max(0, y1 - padding)
        x2 = min(image.shape[1], x2 + padding)
        y2 = min(image.shape[0], y2 + padding)
        
        qr_crop = image[y1:y2, x1:x2]
        
        # Skip very small detections
        if qr_crop.shape[0] < 50 or qr_crop.shape[1] < 50:
            print(f"Skipping small detection {i}: {qr_crop.shape}")
            continue
        
        base_name = os.path.splitext(os.path.basename(image_path))[0]
        
        for scale in scale_factors:
            new_w = int(qr_crop.shape[1] * scale)
            new_h = int(qr_crop.shape[0] * scale)
            
            if new_w < 100 or new_h < 100:
                continue
                
            scaled_qr = cv2.resize(qr_crop, (new_w, new_h), interpolation=cv2.INTER_CUBIC)
            
            unblurred_qr = unblur_image(scaled_qr)
            
            output_path = os.path.join(output_dir, f"{base_name}_qr_{i}_scale_{scale}_conf_{confidence:.2f}.png")
            unblurred_path = os.path.join(output_dir, f"{base_name}_qr_{i}_scale_{scale}_unblurred_conf_{confidence:.2f}.png")
            
            cv2.imwrite(output_path, scaled_qr)
            cv2.imwrite(unblurred_path, unblurred_qr)
            cropped_paths.append(output_path)
            cropped_paths.append(unblurred_path)

    return cropped_paths, detection_count

def decode_qr_qreader(image_path, unique_decodes, processed_images=None):
    if processed_images is None:
        processed_images = set()
        
    # Avoid processing the same image multiple times
    if image_path in processed_images:
        return 0
    processed_images.add(image_path)
    
    decode_start = time.time()
    
    qreader = QReader()
    image = cv2.imread(image_path)
    
    if image is None:
        print(f"Error: Could not load image from {image_path}")
        return 0

    decoded_qrs = qreader.detect_and_decode(image=image)
    
    decode_time = time.time() - decode_start
    timing_data['qreader_decode_times'].append(decode_time)
    
    success_count = 0

    if decoded_qrs:
        for qr in decoded_qrs:
            if qr and len(qr.strip()) > 0:
                print(f"[QReader] {os.path.basename(image_path)} -> {qr} ({decode_time:.4f}s)")
                success_count += 1
                unique_decodes.add(qr)
            else:
                print(f"[QReader] {os.path.basename(image_path)} -> Detected but could not decode ({decode_time:.4f}s)")
    else:
        print(f"[QReader] No QR codes found in {os.path.basename(image_path)} ({decode_time:.4f}s)")
    
    return success_count

def analyze_detection_consistency(tiles_dir, model_path="best.pt"):
    """Analyze detection consistency across tiles"""
    start_time = time.time()
    
    model = YOLO(model_path)
    detection_stats = {}
    
    for tile_file in sorted(os.listdir(tiles_dir)):
        if tile_file.lower().endswith(".png"):
            tile_path = os.path.join(tiles_dir, tile_file)
            
            # Extract position from filename
            if "_x" in tile_file and "_y" in tile_file:
                parts = tile_file.split("_")
                x_part = [p for p in parts if p.startswith("x")]
                y_part = [p for p in parts if p.startswith("y")]
                
                if x_part and y_part:
                    x_pos = int(x_part[0][1:])
                    y_pos = int(y_part[0][1:].split(".")[0])
                    
                    # Run detection
                    image = cv2.imread(tile_path)
                    results = model.predict(image, conf=0.3, verbose=False)
                    detection_count = len(results[0].boxes)
                    
                    detection_stats[tile_file] = {
                        'x': x_pos, 'y': y_pos, 
                        'detections': detection_count,
                        'confidences': [box.conf[0].item() for box in results[0].boxes]
                    }
    
    elapsed_time = time.time() - start_time
    timing_data['detection_analysis_time'] = elapsed_time
    print(f"⏱️  Detection analysis time: {elapsed_time:.4f}s ({elapsed_time*1000:.2f}ms)")
    
    return detection_stats


def print_timing_summary():
    """Print comprehensive timing breakdown"""
    print("\n" + "="*60)
    print("DETAILED TIMING BREAKDOWN")
    print("="*60)
    
    print(f"\n1. TILING PHASE:")
    print(f"   Time: {timing_data['tiling_time']:.4f}s ({timing_data['tiling_time']*1000:.2f}ms)")
    
    print(f"\n2. DETECTION ANALYSIS PHASE:")
    print(f"   Time: {timing_data['detection_analysis_time']:.4f}s ({timing_data['detection_analysis_time']*1000:.2f}ms)")
    
    print(f"\n3. CROPPING PHASE:")
    print(f"   Time: {timing_data['cropping_time']:.4f}s ({timing_data['cropping_time']*1000:.2f}ms)")
    
    if timing_data['yolo_detection_times']:
        total_yolo = sum(timing_data['yolo_detection_times'])
        avg_yolo = total_yolo / len(timing_data['yolo_detection_times'])
        print(f"\n   3a. YOLO Detection Times:")
        print(f"       Total: {total_yolo:.4f}s ({total_yolo*1000:.2f}ms)")
        print(f"       Average: {avg_yolo:.4f}s ({avg_yolo*1000:.2f}ms)")
        print(f"       Count: {len(timing_data['yolo_detection_times'])} detections")
        print(f"       Min: {min(timing_data['yolo_detection_times']):.4f}s")
        print(f"       Max: {max(timing_data['yolo_detection_times']):.4f}s")
    
    if timing_data['unblur_times']:
        total_unblur = sum(timing_data['unblur_times'])
        avg_unblur = total_unblur / len(timing_data['unblur_times'])
        print(f"\n   3b. Unblurring Times:")
        print(f"       Total: {total_unblur:.4f}s ({total_unblur*1000:.2f}ms)")
        print(f"       Average: {avg_unblur:.4f}s ({avg_unblur*1000:.2f}ms)")
        print(f"       Count: {len(timing_data['unblur_times'])} operations")
        print(f"       Min: {min(timing_data['unblur_times']):.4f}s")
        print(f"       Max: {max(timing_data['unblur_times']):.4f}s")
    
    print(f"\n4. DECODING PHASE:")
    print(f"   Time: {timing_data['decoding_time']:.4f}s ({timing_data['decoding_time']*1000:.2f}ms)")
    
    if timing_data['qreader_decode_times']:
        total_qreader = sum(timing_data['qreader_decode_times'])
        avg_qreader = total_qreader / len(timing_data['qreader_decode_times'])
        print(f"\n   4a. QReader Decode Times:")
        print(f"       Total: {total_qreader:.4f}s ({total_qreader*1000:.2f}ms)")
        print(f"       Average: {avg_qreader:.4f}s ({avg_qreader*1000:.2f}ms)")
        print(f"       Count: {len(timing_data['qreader_decode_times'])} attempts")
        print(f"       Min: {min(timing_data['qreader_decode_times']):.4f}s")
        print(f"       Max: {max(timing_data['qreader_decode_times']):.4f}s")
    
    print(f"\n5. TOTAL PIPELINE TIME:")
    print(f"   {timing_data['total_time']:.4f}s ({timing_data['total_time']*1000:.2f}ms)")
    
    # Time distribution
    print(f"\n6. TIME DISTRIBUTION:")
    total = timing_data['total_time']
    if total > 0:
        print(f"   Tiling:              {(timing_data['tiling_time']/total)*100:6.2f}%")
        print(f"   Detection Analysis:  {(timing_data['detection_analysis_time']/total)*100:6.2f}%")
        print(f"   Cropping:            {(timing_data['cropping_time']/total)*100:6.2f}%")
        print(f"   Decoding:            {(timing_data['decoding_time']/total)*100:6.2f}%")
    
    print("="*60)



def main():
    pipeline_start = time.time()
    
    image_path = input("Enter path to the input image: ").strip()
    
    # Validate input
    if not os.path.exists(image_path):
        print(f"Error: Image file not found at {image_path}")
        return
    
    model_path = "best.pt"
    if not os.path.exists(model_path):
        print(f"Warning: Model file not found at {model_path}")
        model_path = input("Enter path to YOLO model file: ").strip()
    
    tiles_dir = "tiles_with_overlap"
    cropped_dir = "cropped_qr_codes"
    
    # Clean up previous runs
    if os.path.exists(tiles_dir):
        import shutil
        shutil.rmtree(tiles_dir)
    if os.path.exists(cropped_dir):
        import shutil
        shutil.rmtree(cropped_dir)
    
    print("=== STEP 1: TILING ===")
    # Calculate tile size to generate approximately 15 tiles
    from PIL import Image as PILImage
    temp_img = PILImage.open(image_path)
    img_w, img_h = temp_img.size
    
    # Calculate tiles in a grid pattern (approximately 4x4 = 16 tiles, close to 15)
    target_tiles = 15
    grid_size = int(np.sqrt(target_tiles))  # ~3.87, rounds to 3
    grid_size = max(3, grid_size)  # Ensure at least 3x3
    
    slice_width = img_w // grid_size
    slice_height = img_h // grid_size
    
    # Ensure minimum tile size
    slice_width = max(640, slice_width)
    slice_height = max(480, slice_height)
    
    print(f"Target tiles: {target_tiles}")
    print(f"Calculated tile size: {slice_width}x{slice_height}")
    
    tile_count = tile_with_overlap(image_path, tiles_dir,
                                 slice_width=slice_width,
                                 slice_height=slice_height,
                                 overlap_width_ratio=0.2, 
                                 overlap_height_ratio=0.2)
    
    print(f"\n=== STEP 2: DETECTION ANALYSIS ===")
    detection_stats = analyze_detection_consistency(tiles_dir, model_path)
    
    total_tile_detections = sum(stats['detections'] for stats in detection_stats.values())
    print(f"Total detections across all tiles: {total_tile_detections}")
    
    # Show tiles with detections
    tiles_with_detections = [name for name, stats in detection_stats.items() if stats['detections'] > 0]
    print(f"Tiles with detections: {len(tiles_with_detections)}")
    for tile_name in tiles_with_detections:
        stats = detection_stats[tile_name]
        avg_conf = sum(stats['confidences']) / len(stats['confidences']) if stats['confidences'] else 0
        print(f"  {tile_name}: {stats['detections']} detections, avg conf: {avg_conf:.2f}")
    
    print(f"\n=== STEP 3: CROPPING QR CODES ===")
    cropping_start = time.time()
    total_detections = 0
    total_decoded = 0
    unique_decodes = set()
    all_cropped = []
    processed_images = set()
    
    for tile_file in sorted(os.listdir(tiles_dir)):
        if tile_file.lower().endswith(".png"):
            tile_path = os.path.join(tiles_dir, tile_file)
            print(f"Processing {tile_file}...")
            cropped_paths, detections = detect_and_crop_qr_yolo(tile_path, model_path, cropped_dir)
            total_detections += detections
            all_cropped.extend(cropped_paths)
    
    timing_data['cropping_time'] = time.time() - cropping_start
    print(f"⏱️  Cropping phase time: {timing_data['cropping_time']:.4f}s ({timing_data['cropping_time']*1000:.2f}ms)")
    
    print(f"\n=== STEP 4: DECODING QR CODES ===")
    decoding_start = time.time()
    for cropped_img in all_cropped:
        total_decoded += decode_qr_qreader(cropped_img, unique_decodes, processed_images)
    
    timing_data['decoding_time'] = time.time() - decoding_start
    print(f"⏱️  Decoding phase time: {timing_data['decoding_time']:.4f}s ({timing_data['decoding_time']*1000:.2f}ms)")

    timing_data['total_time'] = time.time() - pipeline_start

    # === FINAL SUMMARY ===
    print("\n" + "="*50)
    print("FINAL SUMMARY")
    print("="*50)
    print(f"Total tiles generated: {tile_count}")
    print(f"Tiles with detections: {len(tiles_with_detections)}")
    print(f"Total QR codes detected (YOLO): {total_detections}")
    print(f"Total QR codes successfully decoded: {total_decoded}")
    print(f"Total UNIQUE QR codes decoded: {len(unique_decodes)}")
    print(f"Success rate: {(len(unique_decodes)/max(total_detections,1))*100:.1f}%")

    if unique_decodes:
        print("\n--- UNIQUE QR CODES FOUND ---")
        for idx, qr_value in enumerate(sorted(unique_decodes), start=1):
            print(f"{idx}. {qr_value}")
    else:
        print("\n No QR codes were successfully decoded!")
        print("Consider:")
        print("- Adjusting overlap ratios (try 0.3-0.4)")
        print("- Checking YOLO model accuracy")
        print("- Verifying QR code quality in original image")
    
    # Print detailed timing breakdown
    print_timing_summary()


if __name__ == "__main__":
    main()