from ultralytics import YOLO
import cv2
import tkinter as tk
from tkinter import filedialog
from PIL import Image, ImageTk
import pyttsx3
import time
import os

# ================= LOAD MODEL =================
model = YOLO("yolov8n.pt")

# ================= VOICE =================
engine = pyttsx3.init()
engine.setProperty('rate', 150)

# ================= WINDOW =================
root = tk.Tk()
root.title("AI Object Detection")
root.geometry("1400x800")
root.configure(bg="#0f172a")

# ================= HEADER =================
header = tk.Frame(root, bg="#020617", height=60)
header.pack(fill="x")

tk.Label(header, text="🤖 AI Object Detection",
         font=("Segoe UI", 18, "bold"),
         bg="#020617", fg="white").pack(side="left", padx=20)

status_label = tk.Label(header, text="🔴 Idle",
                        font=("Segoe UI", 12),
                        bg="#020617", fg="red")
status_label.pack(side="right", padx=20)

# ================= MAIN =================
main = tk.Frame(root, bg="#0f172a")
main.pack(fill="both", expand=True)

# Sidebar
sidebar = tk.Frame(main, bg="#020617", width=200)
sidebar.pack(side="left", fill="y")

def sidebar_btn(text, command):
    btn = tk.Button(sidebar, text=text, command=command,
                    font=("Segoe UI", 12, "bold"),
                    bg="#020617", fg="white",
                    bd=0, pady=15,
                    activebackground="#1e293b")
    btn.pack(fill="x")
    return btn

# Content
content = tk.Frame(main, bg="#0f172a")
content.pack(side="left", fill="both", expand=True)

canvas = tk.Label(content, bg="black")
canvas.pack(padx=20, pady=20, expand=True)

# Right panel
right_panel = tk.Frame(main, bg="#020617", width=250)
right_panel.pack(side="right", fill="y")

tk.Label(right_panel, text="📋 Detected Objects",
         font=("Segoe UI", 14, "bold"),
         bg="#020617", fg="white").pack(pady=10)

object_list = tk.Listbox(right_panel,
                         font=("Segoe UI", 12),
                         bg="#020617",
                         fg="#00FFAA",
                         bd=0)
object_list.pack(fill="both", expand=True, padx=10, pady=10)

# ================= VARIABLES =================
cap = None
running = False
recording = False
video_writer = None
last_frame = None
spoken_objects = set()

# ================= DISPLAY =================
def show_frame(frame):
    global last_frame

    last_frame = frame.copy()

    # 🎥 SAVE FRAME IF RECORDING
    if recording and video_writer is not None:
        video_writer.write(frame)

    frame = cv2.cvtColor(frame, cv2.COLOR_BGR2RGB)
    img = Image.fromarray(frame)
    imgtk = ImageTk.PhotoImage(img)

    canvas.imgtk = imgtk
    canvas.configure(image=imgtk)

def update_list(labels):
    object_list.delete(0, tk.END)
    for l in set(labels):
        object_list.insert(tk.END, l)

def speak_new_objects(labels):
    global spoken_objects
    for label in set(labels):
        if label not in spoken_objects:
            engine.say(label)
            engine.runAndWait()
            spoken_objects.add(label)

# ================= RECORDING =================
def start_recording():
    global recording, video_writer

    if not running:
        print("❌ Start camera first!")
        return

    if not os.path.exists("recordings"):
        os.makedirs("recordings")

    filename = f"recordings/video_{int(time.time())}.avi"

    # ✅ safer codec
    fourcc = cv2.VideoWriter_fourcc(*'MJPG')

    video_writer = cv2.VideoWriter(filename, fourcc, 20.0, (900, 600))

    if not video_writer.isOpened():
        print("❌ VideoWriter failed!")
        return

    recording = True
    print(f"✅ Recording started: {filename}")

def stop_recording():
    global recording, video_writer

    recording = False

    if video_writer:
        video_writer.release()
        video_writer = None
        print("✅ Recording saved!")
    else:
        print("❌ No recording")

# ================= SCREENSHOT =================
def save_screenshot():
    if last_frame is None:
        print("❌ No frame")
        return

    if not os.path.exists("screenshots"):
        os.makedirs("screenshots")

    filename = f"screenshots/ss_{int(time.time())}.jpg"
    cv2.imwrite(filename, last_frame)
    print(f"📸 Saved: {filename}")

# ================= IMAGE =================
def upload_image():
    global running, spoken_objects
    running = False
    spoken_objects.clear()

    status_label.config(text="🟡 Image Mode", fg="orange")

    path = filedialog.askopenfilename()
    if not path:
        return

    img = cv2.imread(path)

    h, w = img.shape[:2]
    scale = min(900/w, 600/h)
    img = cv2.resize(img, (int(w*scale), int(h*scale)))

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
                        0.8,
                        (0,255,0),
                        2)

            labels.append(label)

    update_list(labels)
    speak_new_objects(labels)
    show_frame(img)

# ================= CAMERA =================
def start_camera():
    global cap, running, spoken_objects
    cap = cv2.VideoCapture(0)
    running = True
    spoken_objects.clear()

    status_label.config(text="🟢 Camera ON", fg="lightgreen")
    update_camera()

def stop_camera():
    global running, cap
    running = False

    if cap:
        cap.release()

    status_label.config(text="🔴 Camera OFF", fg="red")

def update_camera():
    global running, cap

    if not running:
        return

    ret, frame = cap.read()
    if not ret:
        return

    frame = cv2.resize(frame, (900, 600))
    results = model(frame)

    labels = []

    for r in results:
        for box in r.boxes:
            cls = int(box.cls[0])
            label = model.names[cls]
            conf = float(box.conf[0])

            x1, y1, x2, y2 = map(int, box.xyxy[0])

            cv2.rectangle(frame, (x1,y1), (x2,y2), (0,255,0), 2)
            cv2.putText(frame, f"{label} {int(conf*100)}%",
                        (x1, y1-10),
                        cv2.FONT_HERSHEY_SIMPLEX,
                        0.7,
                        (0,255,0),
                        2)

            labels.append(label)

    update_list(labels)
    speak_new_objects(labels)
    show_frame(frame)

    root.after(20, update_camera)

# ================= BUTTONS =================
sidebar_btn("📂 Upload Image", upload_image)
sidebar_btn("📷 Start Camera", start_camera)
sidebar_btn("⛔ Stop Camera", stop_camera)
sidebar_btn("📸 Save Screenshot", save_screenshot)
sidebar_btn("🎥 Start Recording", start_recording)
sidebar_btn("⏹ Stop Recording", stop_recording)

# ================= RUN =================
root.mainloop()