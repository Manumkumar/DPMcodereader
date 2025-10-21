from dynamsoft_barcode_reader_bundle import CaptureVisionRouter
from dynamsoft_barcode_reader_bundle import LicenseManager
import os
import cv2
import numpy as np

# License key
license_key = 't0083YQEAADyL3m8vkrH4hXlVui4FTraxb9H189nMyAwiRZbHl/Qccm+uMu3uGvyEhW8xIKnQz1vR6FhRMPr6mSi5t8J7NSX075vK+2bJlKjoDuteSbg='

# Use raw string for Windows paths
file_name = r"images\dpm11.jpeg"  # Note the 'r' prefix

def preprocess_dpm_image(image_path, output_path="preprocessed_dpm.png"):
    """
    Preprocess image to enhance DPM DataMatrix readability
    Returns the path to the preprocessed image
    """
    print(f"Preprocessing image: {image_path}")
    
    # Read image
    img = cv2.imread(image_path)
    if img is None:
        print(f"Error: Could not read image from {image_path}")
        return None
    
    # Convert to grayscale
    gray = cv2.cvtColor(img, cv2.COLOR_BGR2GRAY)
    
    # Apply multiple preprocessing techniques
    processed_images = []
    
    # 1. CLAHE (Contrast Limited Adaptive Histogram Equalization)
    clahe = cv2.createCLAHE(clipLimit=3.0, tileGridSize=(8, 8))
    enhanced = clahe.apply(gray)
    processed_images.append(("CLAHE", enhanced))
    
    # 2. Bilateral filter + CLAHE
    bilateral = cv2.bilateralFilter(gray, 9, 75, 75)
    enhanced_bilateral = clahe.apply(bilateral)
    processed_images.append(("Bilateral+CLAHE", enhanced_bilateral))
    
    # 3. Morphological operations
    kernel = np.ones((3, 3), np.uint8)
    morph = cv2.morphologyEx(enhanced, cv2.MORPH_CLOSE, kernel)
    processed_images.append(("Morphological", morph))
    
    # 4. Adaptive thresholding
    adaptive = cv2.adaptiveThreshold(
        enhanced, 255, cv2.ADAPTIVE_THRESH_GAUSSIAN_C, 
        cv2.THRESH_BINARY, 11, 2
    )
    processed_images.append(("Adaptive Threshold", adaptive))
    
    # 5. Otsu's thresholding
    _, otsu = cv2.threshold(enhanced, 0, 255, cv2.THRESH_BINARY + cv2.THRESH_OTSU)
    processed_images.append(("Otsu", otsu))
    
    # 6. Inverted adaptive threshold (for white marks on dark surface)
    adaptive_inv = cv2.adaptiveThreshold(
        enhanced, 255, cv2.ADAPTIVE_THRESH_GAUSSIAN_C, 
        cv2.THRESH_BINARY_INV, 11, 2
    )
    processed_images.append(("Adaptive Inverted", adaptive_inv))
    
    # 7. Sharpening
    kernel_sharp = np.array([[-1,-1,-1], [-1,9,-1], [-1,-1,-1]])
    sharpened = cv2.filter2D(enhanced, -1, kernel_sharp)
    processed_images.append(("Sharpened", sharpened))
    
    # 8. Unsharp masking
    gaussian = cv2.GaussianBlur(enhanced, (0, 0), 2.0)
    unsharp = cv2.addWeighted(enhanced, 1.5, gaussian, -0.5, 0)
    processed_images.append(("Unsharp Mask", unsharp))
    
    return processed_images, img

def try_read_barcode(cvr, image_path, template):
    """Try to read barcode from an image"""
    try:
        result = cvr.capture(image_path, template)
        barcode_result = result.get_decoded_barcodes_result()
        
        if barcode_result:
            items = barcode_result.get_items()
            if items and len(items) > 0:
                return items
    except Exception as e:
        pass
    return None

print("Initializing Dynamsoft Barcode Reader...")

# Initialize license
error_code, error_msg = LicenseManager.init_license(license_key)
if error_code != 0:
    print(f"License error code: {error_code}")
    print(f"License error message: {error_msg}")
    exit(1)
else:
    print("License initialized successfully\n")

# Check if file exists
if not os.path.exists(file_name):
    print(f"Error: Image file '{file_name}' not found!")
    print(f"Current directory: {os.getcwd()}")
    exit(1)

# Create router instance
cvr = CaptureVisionRouter()

templates = [
    "ReadBarcodes_ReadRateFirst",
    "ReadBarcodes_Balance",
    "ReadBarcodes_Default"
]
print("STEP 1: Trying original image")
found = False
for template in templates:
    print(f"  Template: {template}...", end=" ")
    items = try_read_barcode(cvr, file_name, template)
    if items:
        print(f" Found {len(items)} barcode(s)!")
        found = True
        for i, item in enumerate(items, 1):
            print(f"\n  Barcode {i}:")
            print(f"    Format: {item.get_format_string()}")
            print(f"    Value: {item.get_text()}")
        break
    else:
        print("No barcode found")

if not found:
    
    print("STEP 2: Trying preprocessed images")
    # Preprocess image
    result = preprocess_dpm_image(file_name)
    
    if result:
        processed_images, original = result
        
        # Try each preprocessed version
        for method_name, processed_img in processed_images:
            # Save temporary preprocessed image
            temp_file = f"temp_preprocessed_{method_name.replace(' ', '_').replace('+', '_')}.png"
            cv2.imwrite(temp_file, processed_img)
            
            print(f"\nTrying {method_name}:")
            
            for template in templates:
                print(f"  Template: {template}...", end=" ")
                items = try_read_barcode(cvr, temp_file, template)
                
                if items:
                    print(f" SUCCESS! Found {len(items)} barcode(s)!")
                    found = True
                    
                    for i, item in enumerate(items, 1):
                        print(f"\n  Barcode {i}:")
                        print(f"    Format: {item.get_format_string()}")
                        print(f"    Value: {item.get_text()}")
                    
                    # Save the successful preprocessed image
                    success_file = f"successful_preprocess_{method_name.replace(' ', '_')}.png"
                    cv2.imwrite(success_file, processed_img)
                    print(f"\n  Saved successful preprocessing to: {success_file}")
                    break
                else:
                    print("failed to save")
            
            # Clean up temp file
            try:
                os.remove(temp_file)
            except:
                pass
            
            if found:
                break

if not found:
    print("\n" + "=" * 60)
    print("No DataMatrix codes found")
    print("=" * 60)
    print("\nSuggestions:")
    print("  1. The DPM mark quality may be too poor")
    print("  2. Try taking a higher resolution photo (300+ DPI)")
    print("  3. Ensure proper lighting (diffused, avoid reflections)")
    print("  4. Clean the marked surface before photographing")
    print("  5. Try different angles if the surface is reflective")
    print("  6. The mark might be too damaged or worn")

 
