import cv2
import easyocr
import sys
import os
import numpy as np
from PIL import Image
import pytesseract

def preprocess_for_metal(image):
    """
    Apply multiple preprocessing techniques optimized for metal surfaces.
    Returns a list of preprocessed images to try OCR on.
    """
    preprocessed = []
    
    # 1. Original grayscale
    gray = cv2.cvtColor(image, cv2.COLOR_BGR2GRAY)
    preprocessed.append(("Grayscale", gray))
    
    # 2. CLAHE - Contrast Limited Adaptive Histogram Equalization
    # Excellent for uneven lighting and low contrast on metal
    clahe = cv2.createCLAHE(clipLimit=3.0, tileGridSize=(8,8))
    clahe_img = clahe.apply(gray)
    preprocessed.append(("CLAHE", clahe_img))
    
    # 3. Adaptive Threshold - Handles shadows and reflections
    adaptive_thresh = cv2.adaptiveThreshold(
        gray, 255, cv2.ADAPTIVE_THRESH_GAUSSIAN_C, 
        cv2.THRESH_BINARY, 11, 2
    )
    preprocessed.append(("Adaptive_Threshold", adaptive_thresh))
    
    # 4. CLAHE + Adaptive Threshold (combination often works best)
    adaptive_clahe = cv2.adaptiveThreshold(
        clahe_img, 255, cv2.ADAPTIVE_THRESH_GAUSSIAN_C,
        cv2.THRESH_BINARY, 11, 2
    )
    preprocessed.append(("CLAHE_Adaptive", adaptive_clahe))
    
    # 5. Bilateral filter + sharpening (reduces noise, keeps edges)
    bilateral = cv2.bilateralFilter(gray, 9, 75, 75)
    kernel_sharpen = np.array([[-1,-1,-1],
                                [-1, 9,-1],
                                [-1,-1,-1]])
    sharpened = cv2.filter2D(bilateral, -1, kernel_sharpen)
    preprocessed.append(("Bilateral_Sharpen", sharpened))
    
    # 6. Morphological operations (removes small noise)
    kernel = cv2.getStructuringElement(cv2.MORPH_RECT, (2,2))
    morph = cv2.morphologyEx(adaptive_clahe, cv2.MORPH_CLOSE, kernel)
    preprocessed.append(("Morphological", morph))
    
    # 7. Otsu's thresholding (automatic threshold selection)
    _, otsu = cv2.threshold(clahe_img, 0, 255, cv2.THRESH_BINARY + cv2.THRESH_OTSU)
    preprocessed.append(("CLAHE_Otsu", otsu))
    
    # 8. Inverted versions (for engraved text that might be darker)
    inverted_adaptive = cv2.bitwise_not(adaptive_clahe)
    preprocessed.append(("Inverted_Adaptive", inverted_adaptive))
    
    return preprocessed

def ocr_with_easyocr(image, method_name):
    """
    Perform OCR using EasyOCR with optimized settings.
    """
    results = []
    try:
        reader = easyocr.Reader(['en'], gpu=False, verbose=False)
        
        # Try different parameter combinations
        detections = reader.readtext(
            image,
            detail=1,
            paragraph=False,
            width_ths=0.5,
            height_ths=0.5,
            mag_ratio=1.5,
            low_text=0.3
        )
        
        for bbox, text, conf in detections:
            if conf > 0.2:  # Lower threshold for metal parts
                results.append({
                    'text': text,
                    'confidence': conf,
                    'engine': f'EasyOCR_{method_name}',
                    'bbox': bbox
                })
    except Exception as e:
        print(f"EasyOCR error on {method_name}: {e}")
    
    return results

def ocr_with_tesseract(image, method_name):
    """
    Perform OCR using Tesseract with multiple configurations.
    """
    results = []
    
    # Multiple PSM (Page Segmentation Mode) configurations
    configs = [
        '--psm 6 --oem 3',  # Assume uniform block of text
        '--psm 7 --oem 3',  # Single line
        '--psm 11 --oem 3', # Sparse text
        '--psm 13 --oem 3', # Raw line
    ]
    
    for config in configs:
        try:
            # Get detailed data from Tesseract
            data = pytesseract.image_to_data(
                image, 
                config=config,
                output_type=pytesseract.Output.DICT
            )
            
            for i, text in enumerate(data['text']):
                if text.strip() and int(data['conf'][i]) > 0:
                    results.append({
                        'text': text,
                        'confidence': int(data['conf'][i]) / 100.0,
                        'engine': f'Tesseract_{method_name}_{config.split()[1]}',
                        'bbox': None
                    })
        except Exception as e:
            print(f"Tesseract error on {method_name} with {config}: {e}")
    
    return results

def merge_and_rank_results(all_results):
    """
    Merge results from all methods and rank by confidence and frequency.
    """
    if not all_results:
        return []
    
    # Group by text (case-insensitive)
    text_groups = {}
    for result in all_results:
        text = result['text'].strip()
        if len(text) > 0:
            text_lower = text.lower()
            if text_lower not in text_groups:
                text_groups[text_lower] = []
            text_groups[text_lower].append(result)
    
    # Rank each group
    ranked = []
    for text_lower, group in text_groups.items():
        avg_conf = sum(r['confidence'] for r in group) / len(group)
        count = len(group)
        best_text = max(group, key=lambda x: x['confidence'])['text']
        
        ranked.append({
            'text': best_text,
            'avg_confidence': avg_conf,
            'detection_count': count,
            'score': avg_conf * (1 + count * 0.1),  # Boost frequently detected text
            'sources': [r['engine'] for r in group]
        })
    
    # Sort by score
    ranked.sort(key=lambda x: x['score'], reverse=True)
    return ranked

def apply_common_fixes(text):
    """
    Apply common OCR error corrections for alphanumeric codes on metal parts.
    """
    fixes = {
        # Common OCR mistakes
        '0': 'O',  # Zero to O (context-dependent, comment out if not needed)
        'l': '1',  # lowercase L to 1
        'I': '1',  # uppercase i to 1
        'S': '5',  # S to 5 (if mostly numeric)
        'B': '8',  # B to 8 (if mostly numeric)
        'G': '6',  # G to 6 (if mostly numeric)
        # Add more based on your specific use case
    }
    
    # Only apply if text looks mostly alphanumeric (serial numbers, part codes)
    # You can customize this logic based on your specific format
    
    return text

def save_debug_images(image_path, preprocessed_images):
    """
    Save all preprocessed images for manual inspection.
    """
    debug_dir = "metal_ocr_debug"
    if not os.path.exists(debug_dir):
        os.makedirs(debug_dir)
    
    base_name = os.path.splitext(os.path.basename(image_path))[0]
    
    for i, (method_name, img) in enumerate(preprocessed_images):
        filename = f"{base_name}_{i+1:02d}_{method_name}.png"
        filepath = os.path.join(debug_dir, filename)
        cv2.imwrite(filepath, img)
    
    print(f"\nDebug images saved in '{debug_dir}' folder")
    return debug_dir

def main():
    print("=" * 60)
    print("METAL PART OCR - Enhanced Multi-Method")
    print("=" * 60)
    
    if len(sys.argv) > 1:
        image_path = sys.argv[1]
    else:
        image_path = input("Enter image path: ").strip().strip('"\'')
    
    if not os.path.exists(image_path):
        print("Error: File not found")
        return
    
    # Load image
    image = cv2.imread(image_path)
    if image is None:
        print("Error: Could not load image")
        return
    
    print(f"\nImage loaded: {image.shape[1]}x{image.shape[0]} pixels")
    print(f"File size: {os.path.getsize(image_path)} bytes")
    
    # Preprocess image with multiple methods
    print("\n" + "-" * 60)
    print("PREPROCESSING IMAGE (8 methods)...")
    print("-" * 60)
    preprocessed_images = preprocess_for_metal(image)
    
    # Save debug images
    debug_dir = save_debug_images(image_path, preprocessed_images)
    
    # Run OCR on all preprocessed versions
    print("\n" + "-" * 60)
    print("RUNNING OCR (EasyOCR + Tesseract on all variants)...")
    print("-" * 60)
    
    all_results = []
    
    for method_name, processed_img in preprocessed_images:
        print(f"Processing: {method_name}...", end=" ")
        
        # EasyOCR
        easy_results = ocr_with_easyocr(processed_img, method_name)
        all_results.extend(easy_results)
        
        # Tesseract
        tess_results = ocr_with_tesseract(processed_img, method_name)
        all_results.extend(tess_results)
        
        print(f"✓ ({len(easy_results) + len(tess_results)} detections)")
    
    print(f"\nTotal detections: {len(all_results)}")
    
    # Merge and rank results
    print("\n" + "=" * 60)
    print("ANALYZING RESULTS...")
    print("=" * 60)
    
    ranked_results = merge_and_rank_results(all_results)
    
    # Display results
    if ranked_results:
        print("\n" + "-" * 60)
        print("TOP RESULTS (ranked by confidence & frequency):")
        print("-" * 60)
        
        for i, result in enumerate(ranked_results[:10], 1):  # Top 10
            print(f"\n{i}. {result['text']}")
            print(f"   Score: {result['score']:.2f} | Avg Confidence: {result['avg_confidence']:.2%}")
            print(f"   Detected {result['detection_count']} times")
            print(f"   Sources: {', '.join(set(result['sources'][:3]))}")
        
        # Best guess
        print("\n" + "=" * 60)
        print("BEST GUESS:")
        print("=" * 60)
        best = ranked_results[0]
        print(f"\n>>> {best['text']} <<<")
        print(f"\n(Confidence: {best['avg_confidence']:.2%}, Detected {best['detection_count']} times)")
        
    else:
        print("\nNo text detected")
        print("\nTroubleshooting:")
        print("1. Check the debug images in:", debug_dir)
        print("2. Ensure text is clearly visible in the image")
        print("3. Try adjusting lighting when capturing the image")
        print("4. Make sure the image is in focus")
    
    print("\n" + "=" * 60)

if __name__ == "__main__":
    main()