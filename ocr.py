import cv2
import easyocr
import sys
import os
import re

def ocr_with_grayscale_image(image_path):
    image = cv2.imread(image_path)
    if image is None:
        return ["Error: Could not load image"]
    
    all_texts = []
    
    # Convert to grayscale
    gray = cv2.cvtColor(image, cv2.COLOR_BGR2GRAY)
    
    # EasyOCR on grayscale
    try:
        reader = easyocr.Reader(['en'], gpu=False, verbose=False)
        results = reader.readtext(gray, width_ths=0.3, height_ths=0.3)
        
        for _, text, conf in results:
            if conf > 0.1:
                all_texts.append(f"EasyOCR: {text}")
    except Exception as e:
        print(f"EasyOCR error: {e}")
    
    return all_texts

def analyze_and_fix_text(texts):
    """
    Analyze OCR results, apply fixes, and return all cleaned texts.
    """
    if not texts:
        return []
    
    print("\nRAW OCR RESULTS")
    for i, text in enumerate(texts):
        print(f"{i+1}. {text}")
    
    # Extract just the text part (remove engine names) and clean up
    cleaned_texts = []
    fixes = {
      
    }
    
    for text in texts:
        clean_text = text.split(':', 1)[1].strip() if ':' in text else text
        
        for wrong, right in fixes.items():
            clean_text = clean_text.replace(wrong, right)
        
        if clean_text:
            cleaned_texts.append(clean_text)
            
    return cleaned_texts

def interactive_ocr_debug(image_path):

    print("OCR DEBUGGING MODE")
    
    image = cv2.imread(image_path)
    if image is None:
        print("Error: Cannot load image")
        return
    
    print(f"Image shape: {image.shape}")
    print(f"Image size: {os.path.getsize(image_path)} bytes")
    
    # Convert to grayscale
    if len(image.shape) == 3:
        gray = cv2.cvtColor(image, cv2.COLOR_BGR2GRAY)
    else:
        gray = image
    
    print(f"Brightness range: {gray.min()} to {gray.max()}")
    print(f"Mean brightness: {gray.mean():.1f}")
    
    # Save only the grayscale version for manual inspection
    debug_dir = "ocr_debug"
    if not os.path.exists(debug_dir):
        os.makedirs(debug_dir)
    
    filepath = os.path.join(debug_dir, "01_grayscale.png")
    cv2.imwrite(filepath, gray)
    print(f"\nSaved grayscale image: {filepath}")
    
    print(f"\nProcessed images saved in '{debug_dir}' folder.")

def main():
    
    print("DottedLED OCR")
    print('-' * 30)
    if len(sys.argv) > 1:
        image_path = sys.argv[1]
    else:
        image_path = input("Enter image path: ").strip().strip('"\'')
    
    if not os.path.exists(image_path):
        print("Error: File not found")
        return
    
    print("\nRUNNING GRAYSCALE OCR")
    print("\n")
    results = ocr_with_grayscale_image(image_path)
    final_texts = analyze_and_fix_text(results)
        
    print(f"\nFINAL RESULT")
    print("\n")
    if final_texts:
        for text in final_texts:
            print(text)
    else:
        print("No valid text found.")

if __name__ == "__main__":
    main()