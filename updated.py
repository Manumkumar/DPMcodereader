import os
import cv2
import numpy as np
import time
from datetime import datetime
from ultralytics import YOLO
from qreader import QReader

class QRCodeDetector:
    def __init__(self, model_path="best.pt"):
        self.model_path = model_path
        self.decoded_codes = []
        # Add timing storage
        self.timing_data = {
            'unblur_times': [],
            'yolo_time': 0,
            'qreader_times': [],
            'total_decode_time': 0,
            'load_time': 0
        }
        
    def unblur_image(self, image):
        start_time = time.time()
        
        if not cv2.cuda.getCudaEnabledDeviceCount() > 0:
            # CPU fallback
            if len(image.shape) == 3:
                gray = cv2.cvtColor(image, cv2.COLOR_BGR2GRAY)
            else:
                gray = image.copy()
            
            sharpen_kernel = np.array([[-1,-1,-1], [-1, 9,-1], [-1,-1,-1]])
            sharpened = cv2.filter2D(gray, -1, sharpen_kernel)
            gaussian = cv2.GaussianBlur(gray, (9, 9), 10.0)
            unsharp_mask = cv2.addWeighted(gray, 1.5, gaussian, -0.5, 0)
            combined = cv2.addWeighted(sharpened, 0.7, unsharp_mask, 0.3, 0)
            
            if len(image.shape) == 3:
                combined = cv2.cvtColor(combined, cv2.COLOR_GRAY2BGR)
            
            elapsed = time.time() - start_time
            self.timing_data['unblur_times'].append(elapsed)
            print(f"      Unblurring (CPU): {elapsed:.4f}s ({elapsed*1000:.2f}ms)")
            return combined
    
    def decode_with_qreader(self, image, detection_num):
        """Decode QR code using QReader with timing"""
        print(f"    Attempting to decode QR #{detection_num}...")
        
        try:
            start_time = time.time()
            qreader = QReader()
            decoded_qrs = qreader.detect_and_decode(image=image)
            elapsed = time.time() - start_time
            self.timing_data['qreader_times'].append(elapsed)
            print(f"      QReader decoding: {elapsed:.4f}s ({elapsed*1000:.2f}ms)")
            
            if decoded_qrs and decoded_qrs[0]:
                return decoded_qrs[0].strip()
            else:
                print(f"      QReader: No QR code decoded")
                return None
        except Exception as e:
            print(f"      QReader failed: {e}")
            return None
    
    def detect_qr_codes_in_image(self, image_path):
        """Detect and decode QR codes in a single image using YOLO"""
        if not os.path.exists(self.model_path):
            print(f"ERROR: YOLO model not found: {self.model_path}")
            return 0, 0
        
        print(f"\n{'='*60}")
        print(f"STEP 1: Loading Image")
        print(f"{'='*60}")
        load_start = time.time()
        
        image = cv2.imread(image_path)
        if image is None:
            print(f"ERROR: Cannot load image: {image_path}")
            return 0, 0
        
        load_time = time.time() - load_start
        self.timing_data['load_time'] = load_time
        print(f"Image loaded: {os.path.basename(image_path)}")
        print(f"Image size: {image.shape[1]}x{image.shape[0]} pixels")
        print(f"Time taken: {load_time:.4f}s ({load_time*1000:.2f}ms)")
        
        print(f"\n{'='*60}")
        print(f"STEP 2: YOLO Detection")
        print(f"{'='*60}")
        yolo_start = time.time()
        
        model = YOLO(self.model_path)
        results = model.predict(image, conf=0.3, iou=0.5, verbose=False)
        
        yolo_time = time.time() - yolo_start
        self.timing_data['yolo_time'] = yolo_time
        print(f"YOLO detection completed")
        print(f"Time taken: {yolo_time:.4f}s ({yolo_time*1000:.2f}ms)")
        
        total_detections = len(results[0].boxes) if results[0].boxes is not None else 0
        total_decoded = 0
        
        print(f"QR codes detected: {total_detections}")
        
        if total_detections == 0:
            return total_detections, total_decoded
        
        print(f"\n{'='*60}")
        print(f"STEP 3: QR Code Decoding")
        print(f"{'='*60}")
        decode_start = time.time()
        
        for i, box in enumerate(results[0].boxes):
            confidence = box.conf[0].item()
            x1, y1, x2, y2 = map(int, box.xyxy[0])
            
            print(f"\n  Processing QR #{i+1}/{total_detections} (confidence: {confidence:.3f})")
            
            # Add padding around detected QR code
            qr_width = x2 - x1
            qr_height = y2 - y1
            padding = max(10, min(qr_width, qr_height) // 10)
            
            x1 = max(0, x1 - padding)
            y1 = max(0, y1 - padding)
            x2 = min(image.shape[1], x2 + padding)
            y2 = min(image.shape[0], y2 + padding)
            
            qr_crop = image[y1:y2, x1:x2]
            
            if qr_crop.shape[0] < 50 or qr_crop.shape[1] < 50:
                print(f"    QR crop too small ({qr_crop.shape[1]}x{qr_crop.shape[0]}), skipping")
                continue
            
            print(f"    Crop size: {qr_crop.shape[1]}x{qr_crop.shape[0]} pixels")
            
            # Try multiple scales and processing for decoding
            scales = [1.0]
            decoded_successfully = False
            
            for scale_idx, scale in enumerate(scales):
                if decoded_successfully:
                    break
                
                scale_start = time.time()
                print(f"    Scale {scale}x:")
                
                new_w = int(qr_crop.shape[1] * scale)
                new_h = int(qr_crop.shape[0] * scale)
                
                if new_w < 100 or new_h < 100:
                    continue
                
                scaled_qr = cv2.resize(qr_crop, (new_w, new_h), interpolation=cv2.INTER_CUBIC)
                scale_time = time.time() - scale_start
                print(f"      Scaling: {scale_time:.4f}s ({scale_time*1000:.2f}ms)")
                
                # Try original and unblurred versions
                for process_idx, processed_img in enumerate([scaled_qr, self.unblur_image(scaled_qr)]):
                    if decoded_successfully:
                        break
                    
                    process_type = "original" if process_idx == 0 else "unblurred"
                    print(f"      Trying {process_type} version:")
                    
                    qr_content = self.decode_with_qreader(processed_img, i+1)
                    
                    if qr_content:
                        total_decoded += 1
                        self.decoded_codes.append({
                            'index': i+1,
                            'data': qr_content,
                            'confidence': confidence,
                            'position': (x1, y1, x2, y2),
                            'scale': scale,
                            'processed': process_type
                        })
                        print(f"      ✓ Successfully decoded!")
                        print(f"      Content: {qr_content[:50]}{'...' if len(qr_content) > 50 else ''}")
                        decoded_successfully = True
                        break
            
            if not decoded_successfully:
                print(f"    ✗ Could not decode QR code #{i+1}")
        
        decode_time = time.time() - decode_start
        self.timing_data['total_decode_time'] = decode_time
        print(f"\nDecoding phase completed")
        print(f"Time taken: {decode_time:.4f}s ({decode_time*1000:.2f}ms)")
        
        return total_detections, total_decoded
    
    def print_timing_summary(self):
        """Print detailed timing breakdown"""
        print(f"\n{'='*60}")
        print(f"DETAILED TIMING BREAKDOWN")
        print(f"{'='*60}")
        
        print(f"\n1. Image Loading Time:")
        print(f"   {self.timing_data['load_time']:.4f}s ({self.timing_data['load_time']*1000:.2f}ms)")
        
        print(f"\n2. YOLO Detection Time:")
        print(f"   {self.timing_data['yolo_time']:.4f}s ({self.timing_data['yolo_time']*1000:.2f}ms)")    
        if self.timing_data['qreader_times']:
            print(f"\n4. QReader Decoding Times:")
            total_qreader = sum(self.timing_data['qreader_times'])
            avg_qreader = total_qreader / len(self.timing_data['qreader_times'])
            print(f"   Total: {total_qreader:.4f}s ({total_qreader*1000:.2f}ms)")
            print(f"   Average: {avg_qreader:.4f}s ({avg_qreader*1000:.2f}ms)")
            print(f"   Count: {len(self.timing_data['qreader_times'])} attempts")
            print(f"   Individual times:")
            for idx, t in enumerate(self.timing_data['qreader_times'], 1):
                print(f"     #{idx}: {t:.4f}s ({t*1000:.2f}ms)")
        
        if self.timing_data['unblur_times']:
            print(f"\n5. Unblurring Times:")
            total_unblur = sum(self.timing_data['unblur_times'])
            avg_unblur = total_unblur / len(self.timing_data['unblur_times'])
            print(f"   Total: {total_unblur:.4f}s ({total_unblur*1000:.2f}ms)")
            print(f"   Average: {avg_unblur:.4f}s ({avg_unblur*1000:.2f}ms)")
            print(f"   Count: {len(self.timing_data['unblur_times'])} operations")
            print(f"   Individual times:")
            for idx, t in enumerate(self.timing_data['unblur_times'], 1):
                print(f"     #{idx}: {t:.4f}s ({t*1000:.2f}ms)")
        
        # Calculate total
        total_time = (self.timing_data['load_time'] + 
                     self.timing_data['yolo_time'] + 
                     self.timing_data['total_decode_time'])
        
        print(f"\n6. Grand Total:")
        print(f"   {total_time:.4f}s ({total_time*1000:.2f}ms)")
        
        print(f"\n{'='*60}")
    
    def process_image(self, image_path):
        """Main processing pipeline for QR code detection and decoding"""
        if not os.path.exists(image_path):
            print(f"ERROR: Image not found: {image_path}")
            return
        
        # Reset timing data
        self.timing_data = {
            'unblur_times': [],
            'yolo_time': 0,
            'qreader_times': [],
            'total_decode_time': 0,
            'load_time': 0
        }
        
        session_start = time.time()
        session_id = datetime.now().strftime("%Y%m%d_%H%M%S")
        
        print(f"\n{'='*60}")
        print(f"QR CODE DETECTION SESSION")
        print(f"{'='*60}")
        print(f"Session ID: {session_id}")
        print(f"Image: {image_path}")
        print(f"Started: {datetime.now().strftime('%Y-%m-%d %H:%M:%S')}")
        
        # Process the image
        total_detections, decoded_count = self.detect_qr_codes_in_image(image_path)
        
        total_time = time.time() - session_start
        
        # Display final summary
        print(f"\n{'='*60}")
        print(f"SESSION SUMMARY")
        print(f"{'='*60}")
        print(f"Total detections: {total_detections}")
        print(f"Successfully decoded: {decoded_count}")
        print(f"Failed to decode: {total_detections - decoded_count}")
        print(f"Total processing time: {total_time:.4f}s ({total_time*1000:.2f}ms)")
        print(f"Average time per QR: {(total_time/total_detections if total_detections > 0 else 0):.4f}s")
        
        if self.decoded_codes:
            print(f"\n{'='*60}")
            print(f"DECODED QR CODES")
            print(f"{'='*60}")
            for code in self.decoded_codes:
                print(f"\nQR #{code['index']}:")
                print(f"  Data: {code['data']}")
                print(f"  Confidence: {code['confidence']:.3f}")
                print(f"  Position: ({code['position'][0]}, {code['position'][1]}) to ({code['position'][2]}, {code['position'][3]})")
                print(f"  Decoded at scale: {code['scale']}x")
                print(f"  Processing: {code['processed']}")
        
        # Print detailed timing breakdown
        self.print_timing_summary()
        
        print(f"{'='*60}\n")


def main():
    """Main function to run QR code detection"""
    print("="*60)
    print("QR CODE DETECTOR WITH DETAILED TIMING")
    print("="*60)
    model_path = "best.pt"
    
    # Initialize detector
    detector = QRCodeDetector(model_path=model_path)
    
    while True:
        # Get image path
        print()
        image_path = input("Enter path to image (or 'q' to quit): ").strip()
        
        # Check for quit command
        if image_path.lower() == 'q':
            print("Exiting...")
            break
        
        # Remove quotes if user wrapped path in quotes
        image_path = image_path.strip('"').strip("'")
        
        # Process the image
        detector.decoded_codes = []  # Reset for new image
        detector.process_image(image_path)
        
        # Ask if user wants to process another image
        continue_choice = input("\nProcess another image? (y/n): ").strip().lower()
        if continue_choice != 'y':
            print("Exiting...")
            break


if __name__ == "__main__":
    main()