from ultralytics import YOLO
import cv2
import pyttsx3
import numpy as np

# Load YOLO model
model = YOLO("yolov8n.pt")

# Voice setup
engine = pyttsx3.init()
engine.setProperty('rate', 150)

# Start camera
cap = cv2.VideoCapture(0)

if not cap.isOpened():
    print("❌ Camera not opening")
    exit()

# Window setup
cv2.namedWindow("YOLO Detection", cv2.WINDOW_NORMAL)
cv2.setWindowProperty("YOLO Detection", cv2.WND_PROP_FULLSCREEN, cv2.WINDOW_FULLSCREEN)

detected_objects = set()

print("👉 Press 'q' to exit")

while True:
    ret, frame = cap.read()
    if not ret:
        break

    # Run detection
    results = model(frame)

    used_positions = []  # For avoiding overlap

    for r in results:
        for box in r.boxes:
            cls = int(box.cls[0])
            label = model.names[cls]
            confidence = float(box.conf[0])

            text = f"{label} {int(confidence * 100)}%"

            x1, y1, x2, y2 = map(int, box.xyxy[0])

            # Draw bounding box
            cv2.rectangle(frame, (x1, y1), (x2, y2), (0, 255, 0), 2)

            # Text settings
            font_scale = 0.7
            thickness = 2

            (tw, th), _ = cv2.getTextSize(
                text,
                cv2.FONT_HERSHEY_SIMPLEX,
                font_scale,
                thickness
            )

            # Default position
            text_x = x1
            text_y = y1 - 10 if y1 > 30 else y2 + th + 10

            # 🚀 Avoid overlapping labels
            for (px, py) in used_positions:
                if abs(text_x - px) < 50 and abs(text_y - py) < 30:
                    text_y += 30

            used_positions.append((text_x, text_y))

            # Keep text inside screen
            text_x = max(10, text_x)
            text_y = max(20, text_y)

            # Background box
            cv2.rectangle(
                frame,
                (text_x, text_y - th - 5),
                (text_x + tw + 5, text_y + 5),
                (0, 255, 0),
                -1
            )

            # Draw text
            cv2.putText(
                frame,
                text,
                (text_x + 2, text_y),
                cv2.FONT_HERSHEY_SIMPLEX,
                font_scale,
                (0, 0, 0),
                thickness
            )

            # Speak once
            if label not in detected_objects:
                print("Detected:", label)
                engine.say(label)
                engine.runAndWait()
                detected_objects.add(label)

    # Show output
    cv2.imshow("YOLO Detection", frame)

    # Exit on Q
    if cv2.waitKey(1) & 0xFF == ord('q'):
        print("Exiting...")
        break

# Cleanup
cap.release()
cv2.destroyAllWindows()