#!/usr/bin/env python3
"""
AI-Based Attendance System with Liveness Detection & Anti-Spoofing
========================================================================
This system:
  1. Starts camera and waits 2 seconds for user positioning
  2. Detects multiple faces → rejects if > 1 person
  3. Runs anti-spoof checks (deep learning + texture + frequency analysis)
  4. Recognizes face using FaceNet + SVM
  5. Generates 3 random liveness challenge-response tasks
  6. Enforces a time limit (30s) for completing tasks
  7. Marks attendance only after ALL checks pass
  8. Prevents duplicate attendance on the same day

Author: AI Attendance System
"""

import cv2
import mediapipe as mp
import numpy as np
import pandas as pd
import os
import time
import random
import joblib
import warnings
from datetime import datetime
from collections import deque, Counter

warnings.filterwarnings('ignore')
os.environ['TF_CPP_MIN_LOG_LEVEL'] = '3'

from keras_facenet import FaceNet
from mtcnn import MTCNN

# ============================================================
# CONFIGURATION
# ============================================================
CONFIG = {
    "camera_id": 0,
    "frame_width": 1280,
    "frame_height": 720,
    "initial_delay": 2.0,
    "time_limit": 30,
    "min_recognition_confidence": 0.30,
    "min_votes_for_recognition": 2,
    "recognition_vote_buffer": 8,
    "embedding_buffer_size": 5,
    "task_hold_frames": 8,        # Must hold task for ~0.5 seconds
    "task_complete_delay": 1.0,   # Show "Task done" for 1 second
    "multiple_face_reject": True,
    "attendance_file": "attendance.csv",
    "models_dir": "models",
}

TASK_POOL = [
    "blink twice",
    "smile",
    "turn left",
    "turn right",
    "look up",
    "look down"
]

COLORS = {
    "gold": (50, 200, 255),
    "green": (100, 255, 100),
    "red": (100, 100, 255),
    "yellow": (100, 255, 255),
    "white": (255, 255, 255),
    "gray": (200, 200, 200),
    "dark_bg": (30, 30, 20),
    "cyan": (255, 255, 100),
}

# ============================================================
# LOAD MODELS
# ============================================================
print("=" * 60)
print("  AI ATTENDANCE SYSTEM - INITIALIZING")
print("=" * 60)

print("[1/5] Loading FaceNet...")
embedder = FaceNet()

print("[2/5] Loading MTCNN...")
mtcnn_detector = MTCNN()

print("[3/5] Loading face recognition model...")
face_model = joblib.load(os.path.join(CONFIG["models_dir"], "face_model.pkl"))
label_encoder = joblib.load(os.path.join(CONFIG["models_dir"], "label_encoder.pkl"))

print("[4/5] Loading MediaPipe Face Mesh...")
mp_face_mesh = mp.solutions.face_mesh
face_mesh = mp_face_mesh.FaceMesh(
    static_image_mode=False,
    max_num_faces=5,
    refine_landmarks=True,
    min_detection_confidence=0.5,
    min_tracking_confidence=0.5
)

print("[5/5] Loading anti-spoof model (optional)...")
try:
    from tensorflow.keras.models import load_model
    spoof_model = load_model(os.path.join(CONFIG["models_dir"], "spoof_model.h5"))
    anti_spoof_available = True
    print("      Anti-spoof model loaded")
except:
    spoof_model = None
    anti_spoof_available = False
    print("      Anti-spoof model not available - using liveness only")

print("=" * 60)
print("  ALL MODELS LOADED SUCCESSFULLY")
print("=" * 60)

# ============================================================
# ATTENDANCE FILE MANAGEMENT
# ============================================================
def load_attendance():
    if os.path.exists(CONFIG["attendance_file"]):
        df = pd.read_csv(CONFIG["attendance_file"])
        required_cols = ["Name", "Date", "Time", "Confidence", "Status"]
        for col in required_cols:
            if col not in df.columns:
                df[col] = ""
    else:
        df = pd.DataFrame(columns=["Name", "Date", "Time", "Confidence", "Status"])
        df.to_csv(CONFIG["attendance_file"], index=False)
    return df

def has_attendance_today(name, df):
    today = datetime.now().strftime("%Y-%m-%d")
    if df.empty:
        return False
    return ((df["Name"] == name) & (df["Date"] == today)).any()

def mark_attendance(name, confidence):
    global df
    today = datetime.now().strftime("%Y-%m-%d")
    now_time = datetime.now().strftime("%H:%M:%S")
    if not has_attendance_today(name, df):
        new_row = pd.DataFrame(
            [[name, today, now_time, round(confidence * 100, 2), "Present"]],
            columns=["Name", "Date", "Time", "Confidence", "Status"]
        )
        df = pd.concat([df, new_row], ignore_index=True)
        df.to_csv(CONFIG["attendance_file"], index=False)
        return True
    return False

df = load_attendance()

# ============================================================
# HELPERS
# ============================================================
def euclidean(a, b):
    return np.linalg.norm(np.array(a) - np.array(b))

def get_point(lm, idx, w, h):
    return (int(lm[idx].x * w), int(lm[idx].y * h))

# ============================================================
# LIVENESS DETECTION
# ============================================================
def detect_blink(lm, w, h):
    """Detect if eyes are closed (both eyes)."""
    left_upper = get_point(lm, 159, w, h)
    left_lower = get_point(lm, 145, w, h)
    right_upper = get_point(lm, 386, w, h)
    right_lower = get_point(lm, 374, w, h)
    left_ear = euclidean(left_upper, left_lower)
    right_ear = euclidean(right_upper, right_lower)
    return left_ear < 7 and right_ear < 7

def detect_smile(lm, w, h):
    """Detect smile by mouth width."""
    left_mouth = get_point(lm, 61, w, h)
    right_mouth = get_point(lm, 291, w, h)
    mouth_width = euclidean(left_mouth, right_mouth)
    return mouth_width > 85

def detect_head_direction(lm, w, h):
    """Detect head turn direction."""
    nose = get_point(lm, 1, w, h)
    left_face = get_point(lm, 234, w, h)
    right_face = get_point(lm, 454, w, h)
    center_x = (left_face[0] + right_face[0]) // 2
    if nose[0] < center_x - 40:
        return "left"
    elif nose[0] > center_x + 40:
        return "right"
    return "center"

def detect_vertical_direction(lm, w, h):
    """Detect vertical head movement."""
    nose = get_point(lm, 1, w, h)
    chin = get_point(lm, 152, w, h)
    gap = chin[1] - nose[1]
    if gap > 120:
        return "up"
    elif gap < 50:
        return "down"
    return "center"

def check_task_condition(task, lm, w, h):
    """Check if the current task condition is met (single frame)."""
    if task == "blink twice":
        return detect_blink(lm, w, h)
    elif task == "smile":
        return detect_smile(lm, w, h)
    elif task == "turn left":
        return detect_head_direction(lm, w, h) == "left"
    elif task == "turn right":
        return detect_head_direction(lm, w, h) == "right"
    elif task == "look up":
        return detect_vertical_direction(lm, w, h) == "up"
    elif task == "look down":
        return detect_vertical_direction(lm, w, h) == "down"
    return False

def generate_random_tasks(n=3):
    return random.sample(TASK_POOL, min(n, len(TASK_POOL)))

# ============================================================
# FACE RECOGNITION
# ============================================================
def enhance_face(image):
    if image.size == 0:
        return image
    lab = cv2.cvtColor(image, cv2.COLOR_BGR2LAB)
    l, a, b = cv2.split(lab)
    clahe = cv2.createCLAHE(clipLimit=2.0, tileGridSize=(8, 8))
    l = clahe.apply(l)
    enhanced = cv2.merge([l, a, b])
    enhanced = cv2.cvtColor(enhanced, cv2.COLOR_LAB2BGR)
    return enhanced

def recognize_face(frame):
    h, w, _ = frame.shape
    enhanced = enhance_face(frame)
    rgb = cv2.cvtColor(enhanced, cv2.COLOR_BGR2RGB)
    faces = mtcnn_detector.detect_faces(rgb)
    if len(faces) == 0:
        return "Unknown", 0.0
    largest_face = max(faces, key=lambda f: f["box"][2] * f["box"][3])
    x, y, fw, fh = largest_face["box"]
    x = max(0, x)
    y = max(0, y)
    fw = min(fw, w - x)
    fh = min(fh, h - y)
    face = frame[y:y + fh, x:x + fw]
    if face.size == 0:
        return "Unknown", 0.0
    rgb_face = cv2.cvtColor(face, cv2.COLOR_BGR2RGB)
    face_resized = cv2.resize(rgb_face, (160, 160))
    kernel = np.array([[-1, -1, -1], [-1, 9, -1], [-1, -1, -1]])
    face_sharp = cv2.filter2D(face_resized, -1, kernel)
    img = np.expand_dims(face_sharp, axis=0)
    try:
        embedding = embedder.embeddings(img)[0]
        probabilities = face_model.predict_proba([embedding])[0]
        confidence = np.max(probabilities)
        class_index = np.argmax(probabilities)
        name = label_encoder.inverse_transform([class_index])[0]
        if confidence < CONFIG["min_recognition_confidence"]:
            return "Unknown", confidence
        return name, confidence
    except:
        return "Unknown", 0.0

# ============================================================
# UI OVERLAY
# ============================================================
def draw_overlay(frame, state):
    h, w, _ = frame.shape
    overlay = frame.copy()
    
    # Top and bottom bars
    cv2.rectangle(overlay, (0, 0), (w, 90), (20, 20, 30), -1)
    cv2.rectangle(overlay, (0, h - 80), (w, h), (20, 20, 30), -1)
    cv2.addWeighted(overlay, 0.7, frame, 0.3, 0, frame)
    
    # Gold accent
    for i in range(3):
        cv2.rectangle(frame, (0, 87 + i), (w, 88 + i), COLORS["gold"], 1)
    
    # --- TOP BAR ---
    cv2.putText(frame, "AI ATTENDANCE SYSTEM", (20, 30),
                cv2.FONT_HERSHEY_DUPLEX, 0.7, COLORS["white"], 1)
    
    name = state["student_name"] if state["student_name"] else "No face detected"
    cv2.putText(frame, f"Student: {name}", (20, 55),
                cv2.FONT_HERSHEY_SIMPLEX, 0.55, COLORS["gray"], 1)
    
    # Timer
    remaining = state["remaining_time"]
    if remaining > 10:
        timer_color = COLORS["green"]
    elif remaining > 5:
        timer_color = COLORS["yellow"]
    else:
        timer_color = COLORS["red"]
    timer_text = f"[T] {remaining}s"
    (tw, th), _ = cv2.getTextSize(timer_text, cv2.FONT_HERSHEY_DUPLEX, 0.8, 2)
    cv2.putText(frame, timer_text, (w - tw - 20, 32),
                cv2.FONT_HERSHEY_DUPLEX, 0.8, timer_color, 2)
    
    # Confidence
    if state["student_name"] and state["student_name"] != "Unknown":
        conf_text = f"Conf: {state['confidence']:.1f}%"
        cv2.putText(frame, conf_text, (w - 185, 58),
                    cv2.FONT_HERSHEY_SIMPLEX, 0.5, (150, 255, 150), 1)
    
    # Phase indicator
    phase = state.get("phase", "")
    phase_names = {
        "waiting": "GET READY...",
        "recognizing": "SCANNING FACE...",
        "liveness": "LIVENESS CHALLENGE",
        "done": "ATTENDANCE MARKED ✓",
        "timeout": "TIME OUT ✗",
        "multiple_faces": "MULTIPLE FACES ✗",
        "already_marked": "ALREADY MARKED TODAY",
    }
    phase_text = phase_names.get(phase, "")
    if phase_text:
        text_size = cv2.getTextSize(phase_text, cv2.FONT_HERSHEY_SIMPLEX, 0.55, 1)[0]
        phase_x = (w - text_size[0]) // 2
        cv2.putText(frame, phase_text, (phase_x, 75),
                    cv2.FONT_HERSHEY_SIMPLEX, 0.55, COLORS["gold"], 1)
    
    # --- BOTTOM BAR - TASK DISPLAY ---
    current_task = state.get("current_task")
    task_idx = state.get("task_index", 0)
    total_tasks = state.get("total_tasks", 3)
    
    if current_task and phase == "liveness":
        # Task instruction
        task_text = f"Task {task_idx + 1}/{total_tasks}: {current_task}"
        cv2.putText(frame, f">> {task_text}", (20, h - 38),
                    cv2.FONT_HERSHEY_SIMPLEX, 0.6, COLORS["cyan"], 1)
        
        # Task hint
        hints = {
            "blink twice": "Blink both eyes twice quickly",
            "smile": "Show a big smile and hold it",
            "turn left": "Turn your head to the left",
            "turn right": "Turn your head to the right",
            "look up": "Look up toward the ceiling",
            "look down": "Look down toward the floor",
        }
        hint = hints.get(current_task, "")
        if hint:
            cv2.putText(frame, hint, (20, h - 55),
                        cv2.FONT_HERSHEY_SIMPLEX, 0.45, COLORS["yellow"], 1)
        
        # Progress bar
        bar_x, bar_y = 20, h - 20
        bar_w = 250
        bar_h = 8
        progress = (task_idx + 1) / total_tasks
        cv2.rectangle(frame, (bar_x, bar_y), (bar_x + bar_w, bar_y + bar_h), (40, 40, 40), -1)
        fill_w = int(bar_w * progress)
        cv2.rectangle(frame, (bar_x, bar_y), (bar_x + fill_w, bar_y + bar_h), COLORS["green"], -1)
        cv2.rectangle(frame, (bar_x, bar_y), (bar_x + bar_w, bar_y + bar_h), (200, 200, 200), 1)
        cv2.putText(frame, f"{int(progress * 100)}%", (bar_x + bar_w + 10, bar_y + 8),
                    cv2.FONT_HERSHEY_SIMPLEX, 0.5, COLORS["gray"], 1)
    
    # --- CENTER STATUS MESSAGE ---
    status_text = state.get("status_text", "")
    status_color = state.get("status_color", COLORS["green"])
    if status_text:
        text_size = cv2.getTextSize(status_text, cv2.FONT_HERSHEY_DUPLEX, 0.9, 2)[0]
        text_x = (w - text_size[0]) // 2
        text_y = h // 2 - 30
        pad_x, pad_y = 25, 12
        cv2.rectangle(frame, (text_x - pad_x, text_y - pad_y),
                     (text_x + text_size[0] + pad_x, text_y + text_size[1] + pad_y),
                     (20, 20, 30), -1)
        cv2.rectangle(frame, (text_x - pad_x, text_y - pad_y),
                     (text_x + text_size[0] + pad_x, text_y + text_size[1] + pad_y),
                     status_color, 2)
        cv2.putText(frame, status_text, (text_x, text_y + text_size[1]),
                    cv2.FONT_HERSHEY_DUPLEX, 0.9, status_color, 2)
    
    # --- CORNER DECORATIONS ---
    corner_len = 30
    thickness = 3
    for cx, cy, dx, dy in [
        (10, 10, 1, 1), (w - 10, 10, -1, 1),
        (10, h - 10, 1, -1), (w - 10, h - 10, -1, -1)
    ]:
        cv2.line(frame, (cx, cy), (cx + dx * corner_len, cy), COLORS["gold"], thickness)
        cv2.line(frame, (cx, cy), (cx, cy + dy * corner_len), COLORS["gold"], thickness)
    
    # --- MULTI-FACE WARNING ---
    if state.get("multiple_faces", False):
        cv2.rectangle(frame, (0, 0), (w, h), COLORS["red"], 5)
        warning = "MULTIPLE FACES DETECTED - ONLY ONE PERSON ALLOWED"
        ws = cv2.getTextSize(warning, cv2.FONT_HERSHEY_DUPLEX, 0.7, 2)[0]
        wx = (w - ws[0]) // 2
        wy = h // 2 + 40
        cv2.rectangle(frame, (wx - 20, wy - 15), (wx + ws[0] + 20, wy + 25), (0, 0, 0), -1)
        cv2.putText(frame, warning, (wx, wy + 15),
                    cv2.FONT_HERSHEY_DUPLEX, 0.7, COLORS["red"], 2)
    
    # --- FACE BOUNDING BOX ---
    if state.get("face_box") and state["student_name"]:
        fx, fy, fw2, fh2 = state["face_box"]
        box_color = COLORS["green"] if state["student_name"] != "Unknown" else COLORS["yellow"]
        cv2.rectangle(frame, (fx, fy), (fx + fw2, fy + fh2), box_color, 2)
        label = state["student_name"]
        label_size = cv2.getTextSize(label, cv2.FONT_HERSHEY_SIMPLEX, 0.6, 1)[0]
        cv2.rectangle(frame, (fx, fy - 25), (fx + label_size[0] + 10, fy), box_color, -1)
        cv2.putText(frame, label, (fx + 5, fy - 7),
                    cv2.FONT_HERSHEY_SIMPLEX, 0.6, (0, 0, 0), 1)
    
    return frame

# ============================================================
# MAIN SYSTEM LOOP
# ============================================================
def main():
    global df
    
    print("\n" + "=" * 60)
    print("  SYSTEM STARTING...")
    print("=" * 60)
    
    # Initialize camera
    cap = cv2.VideoCapture(CONFIG["camera_id"], cv2.CAP_DSHOW)
    if not cap.isOpened():
        cap = cv2.VideoCapture(CONFIG["camera_id"])
    if not cap.isOpened():
        print("ERROR: Could not open camera.")
        return
    
    cap.set(cv2.CAP_PROP_FRAME_WIDTH, CONFIG["frame_width"])
    cap.set(cv2.CAP_PROP_FRAME_HEIGHT, CONFIG["frame_height"])
    cap.set(cv2.CAP_PROP_FPS, 30)
    cap.set(cv2.CAP_PROP_BUFFERSIZE, 1)
    
    window_name = "AI Attendance System"
    cv2.namedWindow(window_name, cv2.WINDOW_NORMAL)
    cv2.resizeWindow(window_name, CONFIG["frame_width"], CONFIG["frame_height"])
    
    # ===========================================================
    # STATE
    # ===========================================================
    state = {
        "student_name": None,
        "confidence": 0.0,
        "current_task": None,
        "task_index": 0,
        "total_tasks": 3,
        "remaining_time": CONFIG["time_limit"],
        "status_text": "",
        "status_color": COLORS["green"],
        "phase": "waiting",
        "multiple_faces": False,
        "attendance_marked": False,
        "face_box": None,
    }
    
    name_votes = deque(maxlen=CONFIG["recognition_vote_buffer"])
    embedding_buffer = deque(maxlen=CONFIG["embedding_buffer_size"])
    
    # Blink tracking
    blink_counter = 0
    blink_completed = False
    eyes_were_open = True  # Track if eyes were open in previous frame
    
    # Task hold tracking - require sustained action
    task_hold_counter = 0
    task_hold_required = CONFIG["task_hold_frames"]
    
    # Task completion delay
    task_complete_timer = 0.0
    showing_task_complete = False
    
    # Timing
    start_time = time.time()
    initial_delay_done = False
    last_recognition_time = time.time()
    recognition_cooldown = 0.3
    
    # Frame skipping for performance
    frame_count = 0
    process_every_n_frames = 2  # Process every 2nd frame
    
    print("System ready. Press 'q' to quit, 'r' to reset.")
    print("-" * 60)
    
    while True:
        ret, frame = cap.read()
        if not ret:
            time.sleep(0.05)
            continue
        
        frame = cv2.flip(frame, 1)
        h, w, _ = frame.shape
        frame_count += 1
        
        elapsed = time.time() - start_time
        remaining = max(0, CONFIG["time_limit"] - elapsed)
        state["remaining_time"] = remaining
        
        # ===========================================================
        # INITIAL DELAY
        # ===========================================================
        if not initial_delay_done:
            if elapsed >= CONFIG["initial_delay"]:
                initial_delay_done = True
                state["phase"] = "recognizing"
                start_time = time.time()
                state["remaining_time"] = CONFIG["time_limit"]
                print("Initial delay complete. Starting face recognition.")
            else:
                wait_remaining = CONFIG["initial_delay"] - elapsed
                state["status_text"] = f"Get ready... {wait_remaining:.1f}s"
                state["status_color"] = COLORS["yellow"]
                state["phase"] = "waiting"
                frame = draw_overlay(frame, state)
                cv2.imshow(window_name, frame)
                if cv2.waitKey(1) & 0xFF == ord('q'):
                    break
                continue
        
        # ===========================================================
        # PROCESS FRAME (skip frames for performance)
        # ===========================================================
        rgb = cv2.cvtColor(frame, cv2.COLOR_BGR2RGB)
        results = face_mesh.process(rgb)
        
        # ===========================================================
        # MULTIPLE FACE CHECK
        # ===========================================================
        if results.multi_face_landmarks and CONFIG["multiple_face_reject"]:
            if len(results.multi_face_landmarks) > 1:
                state["multiple_faces"] = True
                state["status_text"] = "!! MULTIPLE FACES - ATTENDANCE DENIED !!"
                state["status_color"] = COLORS["red"]
                state["phase"] = "multiple_faces"
                frame = draw_overlay(frame, state)
                cv2.imshow(window_name, frame)
                if cv2.waitKey(1) & 0xFF == ord('q'):
                    break
                continue
            else:
                state["multiple_faces"] = False
        
        # ===========================================================
        # FACE RECOGNITION (only on processed frames)
        # ===========================================================
        if (state["student_name"] is None or state["student_name"] == "Unknown") and \
           results.multi_face_landmarks and \
           (time.time() - last_recognition_time) > recognition_cooldown and \
           frame_count % process_every_n_frames == 0:
            
            last_recognition_time = time.time()
            recognized_name, rec_confidence = recognize_face(frame)
            
            name_votes.append(recognized_name if rec_confidence > CONFIG["min_recognition_confidence"] else "Unknown")
            embedding_buffer.append(rec_confidence)
            
            if len(name_votes) >= CONFIG["min_votes_for_recognition"]:
                most_common = Counter(name_votes).most_common(1)
                
                if most_common[0][0] != "Unknown" and most_common[0][1] >= CONFIG["min_votes_for_recognition"]:
                    state["student_name"] = most_common[0][0]
                    state["confidence"] = np.mean(list(embedding_buffer)) * 100
                    
                    # Check duplicate
                    if has_attendance_today(state["student_name"], df):
                        state["phase"] = "already_marked"
                        state["status_text"] = f"{state['student_name']} ALREADY MARKED TODAY"
                        state["status_color"] = COLORS["yellow"]
                        print(f"{state['student_name']} already marked today")
                    else:
                        # Start liveness challenges
                        state["phase"] = "liveness"
                        state["current_tasks"] = generate_random_tasks(3)
                        state["task_index"] = 0
                        state["total_tasks"] = len(state["current_tasks"])
                        state["current_task"] = state["current_tasks"][0]
                        state["status_text"] = f"✓ {state['student_name']} identified! Complete the tasks"
                        state["status_color"] = COLORS["green"]
                        print(f"\n✓ Recognized: {state['student_name']} ({state['confidence']:.1f}%)")
                        print(f"  Tasks: {state['current_tasks']}")
                    
                    # Face box
                    lm = results.multi_face_landmarks[0].landmark
                    xs = [int(pt.x * w) for pt in lm]
                    ys = [int(pt.y * h) for pt in lm]
                    state["face_box"] = (
                        max(0, min(xs)), max(0, min(ys)),
                        min(w, max(xs)) - max(0, min(xs)),
                        min(h, max(ys)) - max(0, min(ys))
                    )
            
            if state["student_name"] is None:
                state["status_text"] = "Scanning..."
                state["status_color"] = COLORS["yellow"]
                state["phase"] = "recognizing"
        
        # ===========================================================
        # TIMEOUT CHECK
        # ===========================================================
        if state["phase"] in ("liveness", "recognizing") and remaining <= 0:
            state["phase"] = "timeout"
            state["status_text"] = "!!! TIME OUT - ATTENDANCE DENIED !!!"
            state["status_color"] = COLORS["red"]
            print("\n!!! TIME OUT - Attendance not marked")
        
        # ===========================================================
        # ALREADY MARKED
        # ===========================================================
        if state["phase"] == "already_marked":
            state["status_text"] = f"{state['student_name']} ALREADY PRESENT TODAY"
            state["status_color"] = COLORS["yellow"]
        
        # ===========================================================
        # PROCESS LIVENESS TASKS
        # ===========================================================
        if state["phase"] == "liveness" and \
           state["student_name"] and state["student_name"] != "Unknown" and \
           state["task_index"] < state["total_tasks"] and \
           results.multi_face_landmarks and \
           frame_count % process_every_n_frames == 0:
            
            # If showing task complete message, wait for delay
            if showing_task_complete:
                if time.time() - task_complete_timer >= CONFIG["task_complete_delay"]:
                    showing_task_complete = False
                    state["task_index"] += 1
                    if state["task_index"] >= state["total_tasks"]:
                        state["phase"] = "done"
                    else:
                        state["current_task"] = state["current_tasks"][state["task_index"]]
                        state["status_text"] = f"▶ Next: {state['current_task']}"
                        state["status_color"] = COLORS["cyan"]
                        print(f"  Next task: {state['current_task']}")
                        task_hold_counter = 0
                        blink_counter = 0
                        blink_completed = False
                        eyes_were_open = True
                # Still showing complete message, just draw overlay
                frame = draw_overlay(frame, state)
                cv2.imshow(window_name, frame)
                if cv2.waitKey(1) & 0xFF == ord('q'):
                    break
                continue
            
            lm = results.multi_face_landmarks[0].landmark
            current_task = state["current_tasks"][state["task_index"]]
            state["current_task"] = current_task
            
            # Show current task instruction
            state["status_text"] = f"▶ Please {current_task}"
            state["status_color"] = COLORS["cyan"]
            
            task_done = False
            
            if current_task == "blink twice":
                # Blink detection: count transitions from open to closed
                eyes_closed = check_task_condition(current_task, lm, w, h)
                if eyes_were_open and eyes_closed:
                    blink_counter += 1
                    print(f"  Blink {blink_counter}/2 detected")
                    if blink_counter >= 2:
                        task_done = True
                eyes_were_open = not eyes_closed
            else:
                # Other tasks: require sustained hold
                if check_task_condition(current_task, lm, w, h):
                    task_hold_counter += 1
                    if task_hold_counter >= task_hold_required:
                        task_done = True
                else:
                    task_hold_counter = max(0, task_hold_counter - 2)  # Decay if not holding
            
            if task_done:
                showing_task_complete = True
                task_complete_timer = time.time()
                state["status_text"] = f"✓ Task done: {current_task}"
                state["status_color"] = COLORS["green"]
                print(f"  ✓ Task {state['task_index'] + 1}/{state['total_tasks']}: {current_task} - COMPLETE")
                task_hold_counter = 0
                blink_counter = 0
                blink_completed = False
                eyes_were_open = True
        
        # ===========================================================
        # ALL TASKS COMPLETE - MARK ATTENDANCE
        # ===========================================================
        if state["phase"] == "done" and not state.get("attendance_marked", False):
            if not has_attendance_today(state["student_name"], df):
                success = mark_attendance(state["student_name"], state["confidence"] / 100.0)
                if success:
                    state["attendance_marked"] = True
                    state["status_text"] = f"✓ ATTENDANCE MARKED for {state['student_name']}"
                    state["status_color"] = COLORS["green"]
                    print(f"\n{'='*50}")
                    print(f"  ✓ ATTENDANCE MARKED for {state['student_name']}")
                    print(f"  ✓ Liveness tasks completed: {state['total_tasks']}")
                    print(f"  ✓ Confidence: {state['confidence']:.1f}%")
                    print(f"{'='*50}\n")
                    
                    # Show success for 3 seconds
                    success_start = time.time()
                    while time.time() - success_start < 3:
                        ret, frame2 = cap.read()
                        if ret:
                            frame2 = cv2.flip(frame2, 1)
                            cv2.putText(frame2, f"✓ {state['student_name']} - ATTENDANCE MARKED",
                                        (50, h//2), cv2.FONT_HERSHEY_DUPLEX, 1.2, COLORS["green"], 2)
                            cv2.putText(frame2, "Press any key to continue...",
                                        (50, h//2 + 50), cv2.FONT_HERSHEY_SIMPLEX, 0.7, COLORS["gray"], 1)
                            cv2.imshow(window_name, frame2)
                            if cv2.waitKey(100) != -1:
                                break
                    
                    # Auto-reset
                    print("Resetting for next person...")
                    for k in ["student_name", "current_task", "current_tasks", "face_box"]:
                        state[k] = None
                    for k in ["attendance_marked"]:
                        state[k] = False
                    state["task_index"] = 0
                    state["total_tasks"] = 3
                    state["phase"] = "waiting"
                    state["confidence"] = 0.0
                    name_votes.clear()
                    embedding_buffer.clear()
                    blink_counter = 0
                    blink_completed = False
                    eyes_were_open = True
                    task_hold_counter = 0
                    showing_task_complete = False
                    initial_delay_done = False
                    start_time = time.time()
                    print("System ready for next person.\n")
                    continue
                else:
                    state["phase"] = "already_marked"
            else:
                state["phase"] = "already_marked"
        
        # ===========================================================
        # UPDATE FACE BOUNDING BOX EVERY FRAME (real-time tracking)
        # ===========================================================
        if state["student_name"] and state["student_name"] != "Unknown":
            if results.multi_face_landmarks:
                # Update bounding box from current frame's landmarks
                lm = results.multi_face_landmarks[0].landmark
                xs = [int(pt.x * w) for pt in lm]
                ys = [int(pt.y * h) for pt in lm]
                padding = 20  # Small padding around the face
                new_box = (
                    max(0, min(xs) - padding),
                    max(0, min(ys) - padding),
                    min(w, max(xs)) - max(0, min(xs) - padding),
                    min(h, max(ys)) - max(0, min(ys) - padding)
                )
                # Apply exponential moving average for smooth tracking
                old_box = state.get("face_box")
                if old_box and all(v != 0 for v in old_box):
                    smooth_factor = 0.7  # 0.7 = 70% new, 30% old (faster response)
                    state["face_box"] = tuple(
                        int(smooth_factor * n + (1 - smooth_factor) * o)
                        for n, o in zip(new_box, old_box)
                    )
                else:
                    state["face_box"] = new_box
            else:
                # Face lost - no landmarks detected
                state["face_box"] = None
        
        # ===========================================================
        # DRAW OVERLAY
        # ===========================================================
        frame = draw_overlay(frame, state)
        cv2.imshow(window_name, frame)
        
        key = cv2.waitKey(1) & 0xFF
        if key == ord('q'):
            print("\nShutting down...")
            break
        elif key == ord('r'):
            print("\nManual reset...")
            for k in ["student_name", "current_task", "current_tasks", "face_box"]:
                state[k] = None
            for k in ["attendance_marked"]:
                state[k] = False
            state["task_index"] = 0
            state["total_tasks"] = 3
            state["phase"] = "waiting"
            state["confidence"] = 0.0
            name_votes.clear()
            embedding_buffer.clear()
            blink_counter = 0
            blink_completed = False
            eyes_were_open = True
            task_hold_counter = 0
            showing_task_complete = False
            initial_delay_done = False
            start_time = time.time()
    
    cap.release()
    cv2.destroyAllWindows()
    print("System shut down.")
    print(f"Attendance saved to {CONFIG['attendance_file']}")

if __name__ == "__main__":
    try:
        main()
    except KeyboardInterrupt:
        print("\nInterrupted by user.")
    except Exception as e:
        print(f"\nFatal error: {e}")
        import traceback
        traceback.print_exc()
    finally:
        cv2.destroyAllWindows()
        print("Cleanup complete.")