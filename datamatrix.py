import sys
import os
import time
from PIL import Image
import numpy as np
from pylibdmtx import pylibdmtx


class DataMatrixDecoder:  
    
    def __init__(self):
        self.decoded_codes = []
    
    def decode_from_image(self, image_path, timeout=None, max_count=None):
        """Decode Data Matrix codes from an image file."""
        try:
            # Check if file exists
            if not os.path.exists(image_path):
                raise FileNotFoundError(f"Image file not found: {image_path}")
            
            # Load image
            image = Image.open(image_path)
            
            # Convert to numpy array (RGB)
            image_array = np.array(image.convert('RGB'))
            
            # Start timing
            start_time = time.time()
            
            # Decode Data Matrix codes
            decoded_objects = pylibdmtx.decode(
                image_array,
                timeout=timeout,
                max_count=max_count
            )
            
            # Calculate decode time
            decode_time = time.time() - start_time
            
            results = []
            for obj in decoded_objects:
                try:
                    data = obj.data.decode('utf-8')
                    results.append({
                        'data': data,
                        'rect': obj.rect,
                        'quality': getattr(obj, 'quality', None)
                    })
                except UnicodeDecodeError:
                    results.append({
                        'data': obj.data,
                        'rect': obj.rect,
                        'quality': getattr(obj, 'quality', None),
                        'raw_bytes': True
                    })
            
            return results, decode_time
            
        except Exception as e:
            raise Exception(f"Error decoding Data Matrix: {e}")
    
    def display_results(self, results, decode_time, image_path):
        """Display the decoding results."""
        print("\n" + "=" * 60)
        print("DATA MATRIX DECODING RESULTS")
        print("=" * 60)
        print(f"Image: {image_path}")
        print(f"Decode Time: {decode_time:.4f} seconds ({decode_time*1000:.2f} ms)")
        print(f"Codes Found: {len(results)}")
        print("=" * 60)
        
        if results:
            print("\nDecoded Data:")
            for i, result in enumerate(results, 1):
                print(f"\nCode #{i}:")
                if result.get('raw_bytes'):
                    print(f"  Data (raw bytes): {result['data']}")
                else:
                    print(f"  Data: {result['data']}")
                print(f"  Position: ({result['rect'].left}, {result['rect'].top})")
                print(f"  Size: {result['rect'].width}x{result['rect'].height}")
                if result['quality']:
                    print(f"  Quality: {result['quality']}")
        else:
            print("\nNo Data Matrix codes were detected in the image.")
        
        print("=" * 60 + "\n")


def main():
    """Main function to run the Data Matrix decoder."""
    decoder = DataMatrixDecoder()
    
    print("=" * 60)
    print("DATA MATRIX IMAGE DECODER")
    print("=" * 60)
    
    while True:
        # Prompt for image path
        image_path = input("\nEnter the path to the image (or 'q' to quit): ").strip()
        
        # Check for quit command
        if image_path.lower() == 'q':
            print("Exiting...")
            break
        
        # Remove quotes if user wrapped path in quotes
        image_path = image_path.strip('"').strip("'")
        
        try:
            # Decode the image
            results, decode_time = decoder.decode_from_image(image_path)
            
            # Display results
            decoder.display_results(results, decode_time, image_path)
            
        except FileNotFoundError as e:
            print(f"\nError: {e}")
        except Exception as e:
            print(f"\nError processing image: {e}")
        
        # Ask if user wants to decode another image
        continue_choice = input("Decode another image? (y/n): ").strip().lower()
        if continue_choice != 'y':
            print("Exiting...")
            break


if __name__ == "__main__":
    main()