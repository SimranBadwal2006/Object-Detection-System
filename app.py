import streamlit as st
from ultralytics import YOLO
import cv2
import numpy as np
from PIL import Image

# Load model
model = YOLO("yolov8n.pt")

st.set_page_config(page_title="AI Object Detection", layout="wide")

st.title("🤖 AI Object Detection (Mobile Ready)")

option = st.radio("Choose Input", ["Upload Image", "Use Camera"])

# ================= IMAGE UPLOAD =================
if option == "Upload Image":
    uploaded_file = st.file_uploader("Upload an image", type=["jpg", "png", "jpeg"])

    if uploaded_file is not None:
        image = Image.open(uploaded_file)
        img = np.array(image)

        results = model(img)

        labels = []

        for r in results:
            for box in r.boxes:
                cls = int(box.cls[0])
                label = model.names[cls]
                conf = float(box.conf[0])

                x1, y1, x2, y2 = map(int, box.xyxy[0])

                cv2.rectangle(img, (x1,y1), (x2,y2), (0,255,0), 2)
                cv2.putText(img, f"{label} {int(conf*100)}%",
                            (x1, y1-10),
                            cv2.FONT_HERSHEY_SIMPLEX,
                            0.7,
                            (0,255,0),
                            2)

                labels.append(label)

        st.image(img, caption="Detected Image", use_container_width=True)

        if labels:
            st.subheader("Detected Objects:")
            st.write(list(set(labels)))

# ================= CAMERA =================
elif option == "Use Camera":
    img_file = st.camera_input("Take a picture")

    if img_file is not None:
        image = Image.open(img_file)
        img = np.array(image)

        results = model(img)

        labels = []

        for r in results:
            for box in r.boxes:
                cls = int(box.cls[0])
                label = model.names[cls]
                conf = float(box.conf[0])

                x1, y1, x2, y2 = map(int, box.xyxy[0])

                cv2.rectangle(img, (x1,y1), (x2,y2), (0,255,0), 2)
                cv2.putText(img, f"{label} {int(conf*100)}%",
                            (x1, y1-10),
                            cv2.FONT_HERSHEY_SIMPLEX,
                            0.7,
                            (0,255,0),
                            2)

                labels.append(label)

        st.image(img, caption="Camera Detection", use_container_width=True)

        if labels:
            st.subheader("Detected Objects:")
            st.write(list(set(labels)))