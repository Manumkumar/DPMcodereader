from ultralytics import YOLO
import os

def main():
    model = YOLO("bestocr.pt")

    image_path = input("Enter the path of the image: ").strip()

    if not os.path.exists(image_path):
        print("Error: Image not found at the given path.")
        return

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
            #conf = float(box.conf[0])
            x1 = float(box.xyxy[0][0])
            y1 = float(box.xyxy[0][1])
            x2 = float(box.xyxy[0][2])
            y2 = float(box.xyxy[0][3])
            x_center = (x1 + x2) / 2
            y_center = (y1 + y2) / 2
            width = x2 - x1
            detections.append((y_center, x_center, label,width))
        detections.sort(key=lambda x: (round(x[0] / 50), x[1]))

        lines = []
        current_line = []
        current_y = None
        prev_x = None
        
        for y, x, label, w in detections:
            if current_y is None or abs(y - current_y) < 50:
                if prev_x is not None and (x - prev_x) > 80:
                    current_line.append(' ')
                current_line.append(label)
                current_y = y if current_y is None else current_y
                prev_x = x
            else:
                if current_line:
                    lines.append(''.join(current_line))
                current_line = [label]
                current_y = y
                prev_x = x
        
        if current_line:
            lines.append(''.join(current_line))
        
        print("\nDetected Text:")
        for line in lines:
            print(line)

    print(f"\nResult image saved in: {results[0].save_dir}")

if __name__ == "__main__":
    main()