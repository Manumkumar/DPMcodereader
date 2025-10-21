from ultralytics import YOLO
import os
import cv2
from datetime import datetime

def capture_image():
    cap = cv2.VideoCapture(0)
    
    if not cap.isOpened():
        print("Error: Cannot access camera")
        return None
    print("\nCamera feed started")
    print("Press 'C' to capture image")
    print("Press 'Q' to quit")
    
    captured_image = None
    
    while True:
        ret, frame = cap.read()
        
        if not ret:
            print("Error: Cannot read frame")
            break     
        cv2.imshow('Camera Feed', frame)
        
        key = cv2.waitKey(1) & 0xFF
        
        if key == ord('c') or key == ord('C'):
            timestamp = datetime.now().strftime("%Y%m%d_%H%M%S")
            filename = f"captured_{timestamp}.jpg"
            cv2.imwrite(filename, frame)
            print(f"\nImage captured: {filename}")
            captured_image = filename
            break
        elif key == ord('q') or key == ord('Q'):
            print("\nCamera closed")
            break
    
    cap.release()
    cv2.destroyAllWindows()
    
    return captured_image

def process_image(image_path, model):
    results = model.predict(
        source=image_path, 
        conf=0.45,
        iou=0.45,
        imgsz=640,
        max_det=300,
        augment=True,
        save=True, 
        show=False
    )

    print("\nInference complete!")

    for r in results:
        boxes = r.boxes
        names = model.names

        if len(boxes) == 0:
            print("No objects detected.")
            continue

        detections = []
        for box in boxes:
            cls_id = int(box.cls[0])
            label = names[cls_id]
            conf = float(box.conf[0])
            x1 = float(box.xyxy[0][0])
            y1 = float(box.xyxy[0][1])
            x2 = float(box.xyxy[0][2])
            y2 = float(box.xyxy[0][3])
            x_center = (x1 + x2) / 2
            y_center = (y1 + y2) / 2
            detections.append((y_center, x_center, label, conf))

        detections.sort(key=lambda x: x[0])

        lines = {}
        line_threshold = 20
        
        for y, x, label, conf in detections:
            line_key = round(y / line_threshold)
            if line_key not in lines:
                lines[line_key] = []
            lines[line_key].append((x, label))
        
        sorted_lines = []
        for line_key in sorted(lines.keys()):
            chars = sorted(lines[line_key], key=lambda item: item[0])
            
            line_text = []
            prev_x = None
            gap_threshold = 50
            
            for x, label in chars:
                if prev_x is not None and (x - prev_x) > gap_threshold:
                    line_text.append(' ')
                line_text.append(label)
                prev_x = x
            
            sorted_lines.append(''.join(line_text))
        
        print("\nDetected Text:")
        for line in sorted_lines:
            print(line)

    print(f"\nResult image saved in: {results[0].save_dir}")

def main():
    model = YOLO("best.pt")

    image_path = capture_image()
    if image_path is None:
        print("No image captured. Exiting.")
        return   
    process_image(image_path, model)

if __name__ == "__main__":
    main()