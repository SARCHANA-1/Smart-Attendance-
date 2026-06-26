import cv2
import mediapipe as mp
import numpy as np
import pandas as pd
import time
import random
from datetime import datetime

# =========================
# FACE + CAMERA INIT
# =========================
mp_face_mesh = mp.solutions.face_mesh
face_mesh = mp_face_mesh.FaceMesh(refine_landmarks=True)

cap = cv2.VideoCapture(0)

# =========================
# ATTENDANCE FILE
# =========================
file = "attendance.csv"

try:
    df = pd.read_csv(file)
except:
    df = pd.DataFrame(columns=["Name", "Date", "Time"])
    df.to_csv(file, index=False)

# =========================
# TASK BANK (IMPROVED)
# =========================
TASK_POOL = [
    "blink",
    "smile",
    "left",
    "right",
    "up",
    "down"
]

# =========================
# SESSION VARIABLES
# =========================
current_tasks = []
task_index = 0
done_tasks = set()

start_time = time.time()
TIME_LIMIT = 30

is_live = False
student_name = "Sarchi"   # ⚠️ replace later with face_recognition output

# =========================
# HELPERS
# =========================
def euclidean(a, b):
    return np.linalg.norm(np.array(a) - np.array(b))

def get_landmark(lm, idx, w, h):
    return int(lm[idx].x * w), int(lm[idx].y * h)

# =========================
# LIVENESS DETECTORS (FIXED)
# =========================
def detect_blink(lm, w, h):
    left_up = get_landmark(lm, 159, w, h)
    left_down = get_landmark(lm, 145, w, h)
    right_up = get_landmark(lm, 386, w, h)
    right_down = get_landmark(lm, 374, w, h)

    return euclidean(left_up, left_down) < 5 and euclidean(right_up, right_down) < 5

def detect_smile(lm, w, h):
    left = get_landmark(lm, 61, w, h)
    right = get_landmark(lm, 291, w, h)
    mouth = euclidean(left, right)
    return mouth > 75

def detect_head(lm, w, h):
    nose = get_landmark(lm, 1, w, h)
    left = get_landmark(lm, 234, w, h)
    right = get_landmark(lm, 454, w, h)

    if nose[0] < left[0] + 25:
        return "left"
    elif nose[0] > right[0] - 25:
        return "right"
    return "center"

def detect_vertical(lm, w, h):
    nose = get_landmark(lm, 1, w, h)
    chin = get_landmark(lm, 152, w, h)

    if nose[1] < chin[1] - 70:
        return "up"
    elif nose[1] > chin[1] - 20:
        return "down"
    return "center"

# =========================
# RANDOM TASK GENERATOR
# =========================
def generate_tasks():
    tasks = random.sample(TASK_POOL, random.randint(3, 5))
    return tasks

current_tasks = generate_tasks()

# =========================
# MAIN LOOP
# =========================
while True:
    ret, frame = cap.read()
    if not ret:
        break

    frame = cv2.flip(frame, 1)
    h, w, _ = frame.shape

    rgb = cv2.cvtColor(frame, cv2.COLOR_BGR2RGB)
    results = face_mesh.process(rgb)

    # =========================
    # UI TEXT
    # =========================
    if task_index < len(current_tasks):
        cv2.putText(frame, f"Task: {current_tasks[task_index]}", (30, 50),
                    cv2.FONT_HERSHEY_SIMPLEX, 1, (0, 255, 0), 2)

    remaining = int(TIME_LIMIT - (time.time() - start_time))
    cv2.putText(frame, f"Time Left: {remaining}", (30, 90),
                cv2.FONT_HERSHEY_SIMPLEX, 1, (0, 0, 255), 2)

    cv2.putText(frame, f"Student: {student_name}", (30, 130),
                cv2.FONT_HERSHEY_SIMPLEX, 1, (255, 255, 0), 2)

    # =========================
    # FACE PROCESSING
    # =========================
    if results.multi_face_landmarks:
        for face_landmarks in results.multi_face_landmarks:
            lm = face_landmarks.landmark

            if task_index < len(current_tasks):

                task = current_tasks[task_index]
                success = False

                if task == "blink":
                    success = detect_blink(lm, w, h)

                elif task == "smile":
                    success = detect_smile(lm, w, h)

                elif task in ["left", "right"]:
                    success = detect_head(lm, w, h) == task

                elif task in ["up", "down"]:
                    success = detect_vertical(lm, w, h) == task

                if success:
                    done_tasks.add(task)
                    task_index += 1

                    # reset timer for next task
                    start_time = time.time()

                    if task_index >= len(current_tasks):
                        is_live = True

    # =========================
    # TIMER STOP CONDITION
    # =========================
    if time.time() - start_time > TIME_LIMIT:
        break

    cv2.imshow("Liveness System", frame)

    if cv2.waitKey(1) & 0xFF == ord('q'):
        break

# =========================
# FINAL RESULT
# =========================
cap.release()
cv2.destroyAllWindows()

date = datetime.now().strftime("%Y-%m-%d")
time_now = datetime.now().strftime("%H:%M:%S")

if is_live:
    df.loc[len(df)] = [student_name, date, time_now]
    df.to_csv(file, index=False)
    print(f"✅ {student_name} PRESENT - Attendance Marked")
else:
    print("❌ FAILED LIVENESS - NOT MARKED")