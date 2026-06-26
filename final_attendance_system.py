"""
AI Attendance System - Proctoring Version
Complete proctoring system with stable identity, state management, and task flow
"""

import cv2
import numpy as np
import pandas as pd
import os
import time
import random
import mediapipe as mp
from datetime import datetime
from collections import deque, defaultdict
from pathlib import Path
from ultralytics import YOLO

# ============================================================================
# CONFIGURATION
# ============================================================================
class Config:
    # Camera
    CAMERA_INDEX = 0
    CAMERA_WIDTH = 1280
    CAMERA_HEIGHT = 720
    PROCESS_EVERY_N_FRAMES = 1
    
    # YOLO Object Detection
    YOLO_MODEL_PATH = "yolov8n.pt"
    YOLO_CONFIDENCE = 0.3  # Lowered for better detection
    FRAUD_OBJECTS = ["cell phone", "laptop", "tv", "monitor", "screen", "tablet", "ipad", "phone"]
    
    # Face Detection
    FACE_SCALE_FACTOR = 1.1
    FACE_MIN_NEIGHBORS = 5
    FACE_MIN_SIZE = (80, 80)
    
    # Face Recognition
    CONFIDENCE_THRESHOLD = 0.90  # Increased to 90% for better accuracy
    TEMPORAL_BUFFER_SIZE = 15  # Increased for more stability
    RECOGNITION_LOCK_FRAMES = 45  # Lock identity for 45 frames (~1.5 seconds)
    
    # Timing
    INITIAL_DELAY = 3.0
    TASK_TIMEOUT = 20.0
    TASK_START_DELAY = 3.0
    FACE_LOST_TIMEOUT = 2.0  # Reset if face lost for 2 seconds
    
    # Fraud Detection - Balanced (YOLO catches phones, relaxed texture/motion for real people)
    MOTION_HISTORY_SIZE = 12
    TEXTURE_HISTORY_SIZE = 12
    TEMPORAL_CHECK_SIZE = 8
    FRAUD_THRESHOLD = 0.7  # Balanced threshold
    
    # Tasks
    TASKS = [
        {"id": "blink", "name": "Blink Twice", "type": "blink"},
        {"id": "smile", "name": "Smile", "type": "smile"},
        {"id": "turn_left", "name": "Turn Left", "type": "head_turn"},
        {"id": "turn_right", "name": "Turn Right", "type": "head_turn"},
        {"id": "look_up", "name": "Look Up", "type": "head_vertical"},
        {"id": "look_down", "name": "Look Down", "type": "head_vertical"}
    ]
    
    TASKS_PER_STUDENT = 3
    
    # Attendance
    ATTENDANCE_FILE = "attendance.csv"
    
    # UI Colors (BGR)
    COLOR_BG = (255, 255, 255)
    COLOR_PANEL = (255, 215, 0)
    COLOR_TEXT = (0, 0, 0)
    COLOR_ACCENT = (255, 215, 0)
    COLOR_SUCCESS = (255, 0, 0)
    COLOR_WARNING = (0, 165, 255)
    COLOR_DANGER = (0, 0, 255)
    COLOR_FACE_BOX = (255, 0, 0)
    COLOR_FRAUD = (0, 0, 255)
    
    # Model Paths
    FACE_MODEL_PATH = "models/face_model.pkl"
    LABEL_ENCODER_PATH = "models/label_encoder.pkl"
    HAAR_CASCADE_PATH = cv2.data.haarcascades + "haarcascade_frontalface_default.xml"


# ============================================================================
# STATE MACHINE
# ============================================================================
class SystemState:
    """Enumeration of system states"""
    SCANNING = "SCANNING"
    RECOGNIZING = "RECOGNIZING"
    RECOGNIZED = "RECOGNIZED"  # Identity locked
    FRAUD_CHECK = "FRAUD_CHECK"
    TASK_DELAY = "TASK_DELAY"
    TASK_ACTIVE = "TASK_ACTIVE"
    TASK_COMPLETED = "TASK_COMPLETED"
    ALL_TASKS_COMPLETED = "ALL_TASKS_COMPLETED"
    ABSENT = "ABSENT"
    FRAUD_DETECTED = "FRAUD_DETECTED"
    COMPLETED = "COMPLETED"


# ============================================================================
# UTILITY FUNCTIONS
# ============================================================================
def safe_load_pickle(path):
    """Safely load pickle/joblib file."""
    try:
        try:
            import joblib
            if os.path.exists(path):
                return joblib.load(path)
        except Exception:
            pass
        
        import pickle
        if os.path.exists(path):
            with open(path, 'rb') as f:
                return pickle.load(f)
    except Exception as e:
        print(f"[ERROR] Loading {path}: {e}")
    return None


def ensure_csv_headers(filepath):
    """Ensure CSV file has proper headers."""
    headers = ["Name", "Date", "Time", "Status", "Confidence", "Task_Assigned"]
    try:
        if not os.path.exists(filepath) or os.path.getsize(filepath) == 0:
            df = pd.DataFrame(columns=headers)
            df.to_csv(filepath, index=False)
            return True
        else:
            df = pd.read_csv(filepath)
            if list(df.columns) != headers:
                df = pd.DataFrame(columns=headers)
                df.to_csv(filepath, index=False)
            return True
    except Exception as e:
        print(f"[ERROR] CSV initialization: {e}")
        return False


# ============================================================================
# FACE DETECTION MODULE
# ============================================================================
class FaceDetector:
    def __init__(self):
        self.mp_face_detection = mp.solutions.face_detection
        self.face_detection = self.mp_face_detection.FaceDetection(
            model_selection=1,
            min_detection_confidence=0.5
        )
        self.last_face_box = None
        self.smoothing_factor = 0.3
        self.face_lost_time = 0
    
    def detect_faces(self, frame):
        """Detect faces in frame using MediaPipe."""
        try:
            h, w = frame.shape[:2]
            rgb = cv2.cvtColor(frame, cv2.COLOR_BGR2RGB)
            results = self.face_detection.process(rgb)
            
            faces = []
            if results.detections:
                for detection in results.detections:
                    bbox = detection.location_data.relative_bounding_box
                    x = int(bbox.xmin * w)
                    y = int(bbox.ymin * h)
                    face_w = int(bbox.width * w)
                    face_h = int(bbox.height * h)
                    
                    x = max(0, x)
                    y = max(0, y)
                    face_w = max(50, face_w)
                    face_h = max(50, face_h)
                    
                    if self.last_face_box is not None:
                        lx, ly, lw, lh = self.last_face_box
                        x = int(lx + (x - lx) * self.smoothing_factor)
                        y = int(ly + (y - ly) * self.smoothing_factor)
                        face_w = int(lw + (face_w - lw) * self.smoothing_factor)
                        face_h = int(lh + (face_h - lh) * self.smoothing_factor)
                    
                    self.last_face_box = (x, y, face_w, face_h)
                    faces.append([x, y, face_w, face_h])
                    
                    # Face found - reset lost timer
                    self.face_lost_time = 0
                    return faces, True
            
            # No face found
            if self.last_face_box is not None:
                self.face_lost_time += 1/30.0  # Approximate time
            
            return [], False
            
        except Exception as e:
            print(f"[ERROR] Face detection: {e}")
            return [], False
    
    def reset(self):
        """Reset face tracker."""
        self.last_face_box = None
        self.face_lost_time = 0


# ============================================================================
# FACE RECOGNITION MODULE
# ============================================================================
class FaceRecognizer:
    def __init__(self):
        self.face_model = None
        self.label_encoder = None
        self.embedder = None
        self.temporal_buffers = {}
        self.initialize_models()
    
    def initialize_models(self):
        """Load FaceNet embedder, SVM classifier, and label encoder."""
        try:
            from keras_facenet import FaceNet
            self.embedder = FaceNet()
            print("[OK] FaceNet embedder loaded")
            
            self.label_encoder = safe_load_pickle(Config.LABEL_ENCODER_PATH)
            if self.label_encoder is None:
                print("[ERROR] Label encoder not found!")
                return
            
            self.face_model = safe_load_pickle(Config.FACE_MODEL_PATH)
            if self.face_model is None:
                print("[ERROR] Face model not found!")
                return
            
            print(f"[OK] Face recognition models loaded")
            print(f"[INFO] Classes: {list(self.label_encoder.classes_)}")
            
        except Exception as e:
            print(f"[ERROR] Model initialization: {e}")
            self.face_model = None
            self.label_encoder = None
            self.embedder = None
    
    def preprocess_face(self, face_img):
        """Preprocess face image for FaceNet."""
        try:
            face_img = cv2.resize(face_img, (160, 160))
            face_img = cv2.cvtColor(face_img, cv2.COLOR_BGR2RGB)
            face_img = face_img.astype('float32')
            face_img = np.expand_dims(face_img, axis=0)
            return face_img
        except Exception as e:
            print(f"[ERROR] Face preprocessing: {e}")
            return None
    
    def get_embedding(self, face_img):
        """Extract embedding from face image using FaceNet."""
        try:
            if self.embedder is None:
                return None
            
            processed = self.preprocess_face(face_img)
            if processed is None:
                return None
            
            embedding = self.embedder.embeddings(processed)[0]
            
            norm = np.linalg.norm(embedding)
            if norm > 0:
                embedding = embedding / norm
            return embedding
        except Exception as e:
            print(f"[ERROR] Embedding extraction: {e}")
            return None
    
    def recognize_face(self, face_img, face_id):
        """Recognize face with strong temporal smoothing for stability."""
        try:
            if self.face_model is None or self.label_encoder is None or self.embedder is None:
                return None, 0.0
            
            embedding = self.get_embedding(face_img)
            if embedding is None:
                return None, 0.0
            
            embedding_batch = np.expand_dims(embedding, axis=0)
            predictions = self.face_model.predict_proba(embedding_batch)[0]
            
            best_idx = np.argmax(predictions)
            confidence = float(predictions[best_idx])
            
            if confidence < Config.CONFIDENCE_THRESHOLD:
                return None, confidence
            
            name = self.label_encoder.classes_[best_idx]
            
            # Strong temporal smoothing - use larger buffer
            if face_id not in self.temporal_buffers:
                self.temporal_buffers[face_id] = deque(maxlen=Config.TEMPORAL_BUFFER_SIZE)
            
            self.temporal_buffers[face_id].append(name)
            
            # Only return stable result after buffer is full
            if len(self.temporal_buffers[face_id]) >= Config.TEMPORAL_BUFFER_SIZE:
                from collections import Counter
                counter = Counter(self.temporal_buffers[face_id])
                smoothed_name = counter.most_common(1)[0][0]
                confidence = counter.most_common(1)[0][1] / len(self.temporal_buffers[face_id])
                return smoothed_name, confidence
            
            return name, confidence
            
        except Exception as e:
            print(f"[ERROR] Face recognition: {e}")
            return None, 0.0
    
    def reset_buffer(self, face_id):
        """Reset temporal buffer for a face."""
        if face_id in self.temporal_buffers:
            self.temporal_buffers[face_id].clear()


# ============================================================================
# LIVENESS / FRAUD DETECTION MODULE
# ============================================================================
class LivenessDetector:
    def __init__(self):
        self.mp_face_mesh = mp.solutions.face_mesh
        self.face_mesh = self.mp_face_mesh.FaceMesh(
            refine_landmarks=True,
            min_detection_confidence=0.5,
            min_tracking_confidence=0.5
        )
        
        self.motion_history = deque(maxlen=Config.MOTION_HISTORY_SIZE)
        self.texture_history = deque(maxlen=Config.TEXTURE_HISTORY_SIZE)
        self.frame_history = deque(maxlen=Config.TEMPORAL_CHECK_SIZE)
        self.landmark_history = deque(maxlen=Config.TEMPORAL_CHECK_SIZE)
        
        # Task state
        self.blink_count = 0
        self.last_blink_state = False
        self.smile_detected = False
        self.head_turn_direction = None
        self.head_vertical_direction = None
        
        # Landmark indices
        self.NOSE = 1
        self.CHIN = 152
        self.LEFT_CHEEK = 234
        self.RIGHT_CHEEK = 454
        self.FOREHEAD = 10
    
    def get_landmark(self, landmarks, idx, w, h):
        """Get pixel coordinates of a landmark."""
        return int(landmarks[idx].x * w), int(landmarks[idx].y * h)
    
    def euclidean_distance(self, p1, p2):
        """Calculate Euclidean distance between two points."""
        return np.sqrt((p1[0] - p2[0])**2 + (p1[1] - p2[1])**2)
    
    def calculate_eye_aspect_ratio(self, landmarks, w, h):
        """Calculate Eye Aspect Ratio (EAR) for blink detection."""
        left_top = self.get_landmark(landmarks, 159, w, h)
        left_bottom = self.get_landmark(landmarks, 145, w, h)
        left_left = self.get_landmark(landmarks, 33, w, h)
        left_right = self.get_landmark(landmarks, 133, w, h)
        
        right_top = self.get_landmark(landmarks, 386, w, h)
        right_bottom = self.get_landmark(landmarks, 374, w, h)
        right_left = self.get_landmark(landmarks, 362, w, h)
        right_right = self.get_landmark(landmarks, 263, w, h)
        
        left_vertical = self.euclidean_distance(left_top, left_bottom)
        left_horizontal = self.euclidean_distance(left_left, left_right)
        left_ear = left_vertical / (left_horizontal + 1e-6)
        
        right_vertical = self.euclidean_distance(right_top, right_bottom)
        right_horizontal = self.euclidean_distance(right_left, right_right)
        right_ear = right_vertical / (right_horizontal + 1e-6)
        
        return (left_ear + right_ear) / 2
    
    def calculate_mouth_aspect_ratio(self, landmarks, w, h):
        """Calculate Mouth Aspect Ratio (MAR) for smile detection."""
        left = self.get_landmark(landmarks, 61, w, h)
        right = self.get_landmark(landmarks, 291, w, h)
        top = self.get_landmark(landmarks, 13, w, h)
        bottom = self.get_landmark(landmarks, 14, w, h)
        
        mouth_width = self.euclidean_distance(left, right)
        mouth_height = self.euclidean_distance(top, bottom)
        
        return mouth_height / (mouth_width + 1e-6)
    
    def detect_blink(self, landmarks, w, h):
        """Detect blink using Eye Aspect Ratio."""
        ear = self.calculate_eye_aspect_ratio(landmarks, w, h)
        blink_threshold = 0.40
        
        is_blinking = ear < blink_threshold
        
        if is_blinking and not self.last_blink_state:
            self.blink_count += 1
            print(f"[BLINK] Detected blink #{self.blink_count} (EAR: {ear:.3f})")
        
        self.last_blink_state = is_blinking
        
        return self.blink_count >= 2
    
    def detect_smile(self, landmarks, w, h):
        """Detect smile using Mouth Aspect Ratio."""
        mar = self.calculate_mouth_aspect_ratio(landmarks, w, h)
        smile_threshold = 0.20
        
        is_smiling = mar > smile_threshold
        
        if is_smiling and not self.smile_detected:
            self.smile_detected = True
            print(f"[SMILE] Detected smile - MAR: {mar:.3f}")
        elif not is_smiling:
            self.smile_detected = False
        
        return self.smile_detected
    
    def detect_head_turn(self, landmarks, w, h):
        """Detect head turn left/right."""
        nose = self.get_landmark(landmarks, self.NOSE, w, h)
        left_cheek = self.get_landmark(landmarks, self.LEFT_CHEEK, w, h)
        right_cheek = self.get_landmark(landmarks, self.RIGHT_CHEEK, w, h)
        
        face_center_x = (left_cheek[0] + right_cheek[0]) / 2
        face_width = abs(right_cheek[0] - left_cheek[0])
        
        deviation = (nose[0] - face_center_x) / (face_width + 1e-6)
        
        current_direction = None
        if deviation < -0.05:
            current_direction = "left"
        elif deviation > 0.05:
            current_direction = "right"
        
        if current_direction != self.head_turn_direction:
            self.head_turn_direction = current_direction
            if current_direction:
                print(f"[TURN] Detected {current_direction} turn - deviation: {deviation:.3f}")
        
        return self.head_turn_direction
    
    def detect_head_vertical(self, landmarks, w, h):
        """Detect head up/down movement."""
        nose = self.get_landmark(landmarks, self.NOSE, w, h)
        chin = self.get_landmark(landmarks, self.CHIN, w, h)
        forehead = self.get_landmark(landmarks, self.FOREHEAD, w, h)
        
        face_height = abs(chin[1] - forehead[1])
        nose_relative = (nose[1] - forehead[1]) / (face_height + 1e-6)
        
        current_direction = None
        if nose_relative < 0.40:
            current_direction = "up"
        elif nose_relative > 0.60:
            current_direction = "down"
        
        if current_direction != self.head_vertical_direction:
            self.head_vertical_direction = current_direction
            if current_direction:
                print(f"[VERTICAL] Detected look {current_direction} - nose_relative: {nose_relative:.3f}")
        
        return self.head_vertical_direction
    
    def analyze_motion(self, frame, face_box):
        """Analyze motion patterns for fraud detection - STRICT."""
        try:
            x, y, w, h = face_box
            face_roi = frame[y:y+h, x:x+w]
            
            if face_roi.size == 0:
                return 0.5
            
            gray = cv2.cvtColor(face_roi, cv2.COLOR_BGR2GRAY)
            laplacian_var = cv2.Laplacian(gray, cv2.CV_64F).var()
            
            self.texture_history.append(laplacian_var)
            
            if len(self.texture_history) < 5:
                return 0.5
            
            texture_std = np.std(self.texture_history)
            texture_mean = np.mean(self.texture_history)
            
            # Balanced thresholds - allow real people
            if texture_mean < 50:
                return 0.3
            if texture_std > 30:
                return 0.8
            
            return 0.5
        except:
            return 0.5
    
    def analyze_temporal_consistency(self, landmarks):
        """Check for temporal inconsistencies - STRICT."""
        try:
            if len(self.landmark_history) < 5:
                self.landmark_history.append(landmarks)
                return 0.5
            
            current = np.array([[lm.x, lm.y] for lm in landmarks])
            prev = np.array([[lm.x, lm.y] for lm in self.landmark_history[-1]])
            
            movement = np.mean(np.abs(current - prev))
            self.landmark_history.append(landmarks)
            
            # Balanced thresholds - allow natural movement
            if movement < 0.001:
                return 0.3
            elif movement > 0.15:
                return 0.4
            else:
                return 0.8
        except:
            return 0.5
    
    def detect_fraud(self, frame, face_box, landmarks):
        """Multi-cue fraud detection - STRICT MODE."""
        try:
            reasons = []
            scores = []
            
            # Cue 1: Texture analysis
            motion_score = self.analyze_motion(frame, face_box)
            scores.append(motion_score)
            if motion_score < 0.5:
                reasons.append("Low texture variance (possible photo/video)")
            
            # Cue 2: Temporal consistency
            temporal_score = self.analyze_temporal_consistency(landmarks)
            scores.append(temporal_score)
            if temporal_score < 0.5:
                reasons.append("Abnormal motion pattern (possible replay)")
            
            # Cue 3: Head movement
            w, h = frame.shape[1], frame.shape[0]
            head_dir = self.detect_head_turn(landmarks, w, h)
            head_vert = self.detect_head_vertical(landmarks, w, h)
            
            if len(self.landmark_history) > 5:
                recent_positions = []
                for lm_hist in list(self.landmark_history)[-5:]:
                    nose = self.get_landmark(lm_hist, self.NOSE, w, h)
                    recent_positions.append(nose)
                
                if len(recent_positions) >= 3:
                    movements = []
                    for i in range(1, len(recent_positions)):
                        movements.append(self.euclidean_distance(recent_positions[i-1], recent_positions[i]))
                    
                    avg_movement = np.mean(movements)
                    if avg_movement < 0.3:
                        reasons.append("No natural head movement (possible photo/video)")
                        scores.append(0.3)
                    else:
                        scores.append(0.8)
            
            # Cue 4: Screen glare/reflection detection (common in phone/laptop screens)
            face_roi = frame[face_box[1]:face_box[1]+face_box[3], face_box[0]:face_box[0]+face_box[2]]
            if face_roi.size > 0:
                gray = cv2.cvtColor(face_roi, cv2.COLOR_BGR2GRAY)
                brightness = np.mean(gray)
                if brightness > 180:  # Lowered threshold to catch more screens
                    reasons.append("Screen glare detected (possible video/photo)")
                    scores.append(0.3)
                
                # Cue 5: Check for moiré patterns (common in phone photos of screens)
                laplacian = cv2.Laplacian(gray, cv2.CV_64F)
                laplacian_var = laplacian.var()
                if laplacian_var < 100:  # Very smooth = likely screen
                    reasons.append("Screen pattern detected (possible photo of screen)")
                    scores.append(0.3)
            
            # Calculate overall fraud score - require 3+ strong reasons
            avg_score = np.mean(scores) if scores else 0.5
            is_fraud = len(reasons) >= 3 and avg_score < Config.FRAUD_THRESHOLD
            
            if is_fraud:
                print(f"[FRAUD] Detected - Score: {avg_score:.2f}, Reasons: {reasons}")
            
            return is_fraud, avg_score, reasons
            
        except Exception as e:
            print(f"[ERROR] Fraud detection: {e}")
            return False, 0.5, []
    
    def reset_task_state(self):
        """Reset task-specific state."""
        self.blink_count = 0
        self.last_blink_state = False
        self.smile_detected = False
        self.head_turn_direction = None
        self.head_vertical_direction = None
    
    def reset(self):
        """Reset all liveness state."""
        self.motion_history.clear()
        self.texture_history.clear()
        self.frame_history.clear()
        self.landmark_history.clear()
        self.reset_task_state()


# ============================================================================
# ATTENDANCE MANAGER
# ============================================================================
class AttendanceManager:
    def __init__(self):
        ensure_csv_headers(Config.ATTENDANCE_FILE)
        self.marked_today = set()
        self.fraud_marked_today = set()
        self.load_today_attendance()
    
    def load_today_attendance(self):
        """Load today's attendance to prevent duplicates."""
        try:
            today = datetime.now().strftime("%Y-%m-%d")
            if os.path.exists(Config.ATTENDANCE_FILE):
                df = pd.read_csv(Config.ATTENDANCE_FILE)
                if "Date" in df.columns and "Name" in df.columns and "Status" in df.columns:
                    today_df = df[df["Date"] == today]
                    for _, row in today_df.iterrows():
                        name = row["Name"]
                        status = row["Status"]
                        if status == "Fraud Detected":
                            self.fraud_marked_today.add(name)
                        elif status in ["Present", "Absent"]:
                            self.marked_today.add(name)
        except Exception as e:
            print(f"[ERROR] Loading attendance: {e}")
            self.marked_today = set()
            self.fraud_marked_today = set()
    
    def can_mark_attendance(self, name, status):
        """Check if attendance can be marked."""
        if status == "Fraud Detected":
            return name not in self.fraud_marked_today
        else:
            return name not in self.marked_today and name not in self.fraud_marked_today
    
    def mark_attendance(self, name, confidence, status, task=""):
        """Mark attendance in CSV."""
        try:
            now = datetime.now()
            date_str = now.strftime("%Y-%m-%d")
            time_str = now.strftime("%H:%M:%S")
            
            if not self.can_mark_attendance(name, status):
                return False
            
            entry = {
                "Name": name,
                "Date": date_str,
                "Time": time_str,
                "Status": status,
                "Confidence": f"{confidence:.2f}",
                "Task_Assigned": task
            }
            
            df = pd.DataFrame([entry])
            with open(Config.ATTENDANCE_FILE, 'a', newline='') as f:
                f.write('\n')  # Ensure new line before each entry
                df.to_csv(f, header=False, index=False)
            
            if status == "Fraud Detected":
                self.fraud_marked_today.add(name)
            else:
                self.marked_today.add(name)
            
            print(f"[OK] Attendance marked: {name} - {status}")
            return True
            
        except Exception as e:
            print(f"[ERROR] Marking attendance: {e}")
            return False


# ============================================================================
# TASK MANAGER
# ============================================================================
class TaskManager:
    def __init__(self):
        self.current_task = None
        self.task_start_time = 0
        self.task_assigned_time = 0
        self.completed_tasks = set()
        self.task_history = defaultdict(list)
        self.task_active = False
        self.tasks_queue = []
        self.current_student = None
        self.tasks_completed_count = 0
    
    def assign_tasks(self, student_name):
        """Assign 3 random tasks for a student."""
        try:
            self.current_student = student_name
            self.tasks_queue = []
            self.tasks_completed_count = 0
            
            recent_tasks = set(self.task_history.get(student_name, []))
            available_tasks = [t for t in Config.TASKS if t["id"] not in recent_tasks]
            
            if len(available_tasks) < Config.TASKS_PER_STUDENT:
                available_tasks = Config.TASKS
                self.task_history[student_name] = []
                recent_tasks = set()
            
            selected_ids = set()
            for _ in range(Config.TASKS_PER_STUDENT):
                candidates = [t for t in available_tasks if t["id"] not in selected_ids]
                if not candidates:
                    candidates = Config.TASKS
                task = random.choice(candidates)
                self.tasks_queue.append(task)
                self.task_history[student_name].append(task["id"])
                selected_ids.add(task["id"])
            
            if len(self.task_history[student_name]) > 5:
                self.task_history[student_name] = self.task_history[student_name][-5:]
            
            self._load_next_task()
            
            print(f"[TASKS] Assigned {Config.TASKS_PER_STUDENT} tasks to {student_name}: {[t['name'] for t in self.tasks_queue]}")
            return self.tasks_queue
        except Exception as e:
            print(f"[ERROR] Assigning tasks: {e}")
            return None
    
    def _load_next_task(self):
        """Load next task from queue."""
        if self.tasks_queue:
            self.current_task = self.tasks_queue.pop(0)
            self.task_start_time = time.time()
            self.task_assigned_time = time.time()
            self.task_active = False
            return True
        else:
            self.current_task = None
            return False
    
    def complete_current_task(self):
        """Mark current task as completed and load next."""
        self.tasks_completed_count += 1
        completed_task = self.current_task
        has_next = self._load_next_task()
        return has_next, completed_task
    
    def get_time_remaining(self):
        """Get remaining time for current task."""
        if self.current_task is None:
            return 0
        elapsed = time.time() - self.task_start_time
        remaining = Config.TASK_TIMEOUT - elapsed
        return max(0, remaining)
    
    def get_delay_remaining(self):
        """Get remaining delay before task becomes active."""
        if self.current_task is None or self.task_active:
            return 0
        elapsed = time.time() - self.task_assigned_time
        remaining = Config.TASK_START_DELAY - elapsed
        return max(0, remaining)
    
    def is_task_active(self):
        """Check if task is currently active (after delay)."""
        if self.current_task is None:
            return False
        if self.task_active:
            return True
        if time.time() - self.task_assigned_time >= Config.TASK_START_DELAY:
            self.task_active = True
            return True
        return False
    
    def is_expired(self):
        """Check if task has expired."""
        if self.current_task is None:
            return False
        return time.time() - self.task_start_time > Config.TASK_TIMEOUT
    
    def has_more_tasks(self):
        """Check if there are more tasks in queue."""
        return len(self.tasks_queue) > 0 or self.current_task is not None
    
    def reset(self):
        """Reset task manager."""
        self.current_task = None
        self.task_start_time = 0
        self.task_assigned_time = 0
        self.task_active = False
        self.tasks_queue = []
        self.current_student = None
        self.tasks_completed_count = 0


# ============================================================================
# UI RENDERER
# ============================================================================
class UIRenderer:
    def __init__(self):
        self.font = cv2.FONT_HERSHEY_SIMPLEX
        self.font_scale = 0.7
        self.thickness = 2
    
    def draw_frame(self, frame, face_data, state, status_text, task_mgr, 
                   time_remaining, delay_remaining, attendance_completed=False):
        """Draw complete UI overlay based on system state."""
        try:
            h, w = frame.shape[:2]
            
            # Draw face boxes
            self._draw_face_boxes(frame, face_data)
            
            # Draw state-specific UI
            if state == SystemState.COMPLETED or attendance_completed:
                self._draw_completion_screen(frame, w, h, face_data)
            elif state in [SystemState.TASK_DELAY, SystemState.TASK_ACTIVE]:
                self._draw_task_ui(frame, w, h, face_data, status_text, task_mgr, 
                                 time_remaining, delay_remaining)
            else:
                self._draw_scanning_ui(frame, w, h, face_data, status_text)
            
            return frame
        except Exception as e:
            print(f"[ERROR] UI rendering: {e}")
            return frame
    
    def _draw_completion_screen(self, frame, w, h, face_data):
        """Draw completion screen."""
        try:
            is_fraud = face_data.get("is_fraud", False)
            
            if is_fraud:
                # Fraud screen - RED
                bar_height = 180
                cv2.rectangle(frame, (0, h - bar_height), (w, h), (0, 0, 255), -1)
                cv2.line(frame, (0, h - bar_height), (w, h - bar_height), (255, 215, 0), 4)
                
                name = face_data.get("name", "Student")
                
                y_offset = h - 140
                cv2.putText(frame, "FRAUD ATTENDANCE DETECTED", (w // 2 - 320, y_offset), self.font, 1.3, 
                           (255, 255, 255), 4, cv2.LINE_AA)
                y_offset += 50
                cv2.putText(frame, f"For: {name}", (w // 2 - 120, y_offset), self.font, 1.2, 
                           (255, 215, 0), 3, cv2.LINE_AA)
                y_offset += 45
                cv2.putText(frame, "Press Q to Quit or C to Refresh", (w // 2 - 280, y_offset), self.font, 0.9, 
                           (255, 255, 255), 2, cv2.LINE_AA)
            else:
                # Normal attendance screen - GREEN
                bar_height = 180
                cv2.rectangle(frame, (0, h - bar_height), (w, h), (0, 255, 0), -1)
                cv2.line(frame, (0, h - bar_height), (w, h - bar_height), (255, 215, 0), 4)
                
                name = face_data.get("name", "Student")
                
                y_offset = h - 140
                cv2.putText(frame, "ATTENDANCE MARKED", (w // 2 - 250, y_offset), self.font, 1.5, 
                           (255, 255, 255), 4, cv2.LINE_AA)
                y_offset += 50
                cv2.putText(frame, f"For: {name}", (w // 2 - 120, y_offset), self.font, 1.2, 
                           (255, 215, 0), 3, cv2.LINE_AA)
                y_offset += 45
                cv2.putText(frame, "Press Q to Quit or C to Refresh", (w // 2 - 280, y_offset), self.font, 0.9, 
                           (255, 255, 255), 2, cv2.LINE_AA)
        except Exception as e:
            print(f"[ERROR] Drawing completion screen: {e}")
    
    def _draw_task_ui(self, frame, w, h, face_data, status_text, task_mgr, 
                     time_remaining, delay_remaining):
        """Draw task UI with bottom bar."""
        try:
            bar_height = 160
            cv2.rectangle(frame, (0, h - bar_height), (w, h), (255, 0, 0), -1)
            cv2.line(frame, (0, h - bar_height), (w, h - bar_height), (255, 215, 0), 4)
            
            # Left side - Name and Confidence
            name = face_data.get("name", "Scanning...")
            confidence = face_data.get("confidence", 0)
            
            if name and name != "Scanning...":
                name_text = f"Name: {name}"
                conf_text = f"Confidence: {confidence:.0%}"
                cv2.putText(frame, name_text, (20, h - 120), self.font, 0.9, (255, 255, 255), 2, cv2.LINE_AA)
                cv2.putText(frame, conf_text, (20, h - 85), self.font, 0.8, (255, 215, 0), 2, cv2.LINE_AA)
            
            # Center - Task list
            if task_mgr.current_task or task_mgr.tasks_queue:
                y_offset = h - 125
                cv2.putText(frame, "Tasks Remaining:", (w // 2 - 180, y_offset), self.font, 0.8, 
                           (255, 215, 0), 2, cv2.LINE_AA)
                y_offset += 30
                
                if task_mgr.current_task:
                    task = task_mgr.current_task
                    if not task_mgr.is_task_active():
                        delay_text = f"  {task_mgr.tasks_completed_count+1}. {task['name']} (Get Ready...)"
                        cv2.putText(frame, delay_text, (w // 2 - 180, y_offset), self.font, 0.8, 
                                   (255, 255, 255), 2, cv2.LINE_AA)
                    else:
                        task_text = f"  {task_mgr.tasks_completed_count+1}. {task['name']} - {int(time_remaining)}s"
                        cv2.putText(frame, task_text, (w // 2 - 180, y_offset), self.font, 0.8, 
                                   (0, 255, 0), 2, cv2.LINE_AA)
                    y_offset += 25
                
                for i, task in enumerate(task_mgr.tasks_queue[:2]):
                    task_text = f"  {task_mgr.tasks_completed_count+i+2}. {task['name']}"
                    cv2.putText(frame, task_text, (w // 2 - 180, y_offset), self.font, 0.7, 
                               (200, 200, 200), 2, cv2.LINE_AA)
                    y_offset += 22
            
            # Right side - Status
            status_text = f"Status: {status_text}"
            cv2.putText(frame, status_text, (w - 350, h - 85), self.font, 0.8, 
                       (255, 255, 255), 2, cv2.LINE_AA)
        except Exception as e:
            print(f"[ERROR] Drawing task UI: {e}")
    
    def _draw_scanning_ui(self, frame, w, h, face_data, status_text):
        """Draw scanning UI."""
        try:
            bar_height = 100
            cv2.rectangle(frame, (0, h - bar_height), (w, h), (255, 0, 0), -1)
            cv2.line(frame, (0, h - bar_height), (w, h - bar_height), (255, 215, 0), 4)
            
            status_text = f"Status: {status_text}"
            cv2.putText(frame, status_text, (w - 350, h - 55), self.font, 0.8, 
                       (255, 255, 255), 2, cv2.LINE_AA)
        except Exception as e:
            print(f"[ERROR] Drawing scanning UI: {e}")
    
    def _draw_face_boxes(self, frame, face_data):
        """Draw face bounding boxes."""
        try:
            if not face_data or "box" not in face_data:
                return
            
            x, y, w, h = face_data["box"]
            name = face_data.get("name")
            confidence = face_data.get("confidence", 0)
            is_fraud = face_data.get("is_fraud", False)
            
            if is_fraud:
                box_color = Config.COLOR_FRAUD
            elif name:
                box_color = Config.COLOR_FACE_BOX
            else:
                box_color = Config.COLOR_WARNING
            
            cv2.rectangle(frame, (x, y), (x + w, y + h), box_color, 4)
            
            if name:
                label_text = f"{name} ({confidence:.0%})"
            elif confidence > 0:
                label_text = f"Unknown ({confidence:.0%})"
            else:
                label_text = ""
            
            if label_text:
                (text_w, text_h), _ = cv2.getTextSize(label_text, self.font, 0.7, 2)
                cv2.rectangle(frame, (x, y - text_h - 15), 
                            (x + text_w + 15, y), box_color, -1)
                cv2.putText(frame, label_text, (x + 7, y - 7), self.font, 
                           0.7, Config.COLOR_TEXT, 2, cv2.LINE_AA)
            
            if is_fraud:
                cv2.putText(frame, "FRAUD", (x, y + h + 35), self.font, 
                           1.0, Config.COLOR_FRAUD, 3, cv2.LINE_AA)
        except Exception as e:
            print(f"[ERROR] Drawing face boxes: {e}")


# ============================================================================
# MAIN ATTENDANCE SYSTEM - PROCTORING VERSION
# ============================================================================
class AttendanceSystem:
    def __init__(self):
        self.running = False
        self.frame_count = 0
        
        # Initialize components
        print("[INIT] Initializing Face Detector...")
        self.face_detector = FaceDetector()
        
        print("[INIT] Initializing Face Recognizer...")
        self.face_recognizer = FaceRecognizer()
        
        print("[INIT] Initializing Liveness Detector...")
        self.liveness_detector = LivenessDetector()
        
        print("[INIT] Initializing YOLO Object Detector...")
        self.yolo_model = YOLO(Config.YOLO_MODEL_PATH)
        print("[OK] YOLO model loaded")
        
        print("[INIT] Initializing Attendance Manager...")
        self.attendance_mgr = AttendanceManager()
        
        print("[INIT] Initializing Task Manager...")
        self.task_mgr = TaskManager()
        
        print("[INIT] Initializing UI Renderer...")
        self.ui_renderer = UIRenderer()
        
        # State management - PROCTORING STYLE
        self.current_state = SystemState.SCANNING
        self.locked_identity = None  # Locked name once recognized
        self.locked_confidence = 0.0
        self.locked_face_box = None
        self.recognition_lock_counter = 0
        
        self.face_data = {}
        self.is_fraud = False
        self.fraud_reasons = []
        self.fraud_score = 0.5
        self.attendance_completed = False
        self.detected_objects = []
        
        # Timing
        self.start_time = time.time()
        self.initialized = False
        self.state_start_time = 0
        
        # Camera
        self.cap = None
        
        print("[OK] System initialized")
    
    def initialize_camera(self):
        """Initialize camera with multiple fallback options."""
        try:
            if self.cap is not None:
                self.cap.release()
                self.cap = None
            
            print(f"[CAMERA] Trying to open camera {Config.CAMERA_INDEX}...")
            
            backends = [
                (cv2.CAP_DSHOW, "DirectShow"),
                (cv2.CAP_MSMF, "MSMF"),
                (cv2.CAP_ANY, "Any")
            ]
            
            for backend, backend_name in backends:
                try:
                    print(f"[CAMERA] Trying {backend_name} backend...")
                    self.cap = cv2.VideoCapture(Config.CAMERA_INDEX, backend)
                    
                    if self.cap.isOpened():
                        print(f"[OK] Camera opened with {backend_name}")
                        
                        self.cap.set(cv2.CAP_PROP_FRAME_WIDTH, Config.CAMERA_WIDTH)
                        self.cap.set(cv2.CAP_PROP_FRAME_HEIGHT, Config.CAMERA_HEIGHT)
                        self.cap.set(cv2.CAP_PROP_BUFFERSIZE, 1)
                        
                        ret, frame = self.cap.read()
                        if ret and frame is not None:
                            actual_w = self.cap.get(cv2.CAP_PROP_FRAME_WIDTH)
                            actual_h = self.cap.get(cv2.CAP_PROP_FRAME_HEIGHT)
                            print(f"[OK] Camera initialized: {actual_w}x{actual_h}")
                            return True
                        else:
                            print(f"[WARN] {backend_name}: Cannot read frame")
                            self.cap.release()
                            self.cap = None
                    else:
                        print(f"[WARN] {backend_name}: Cannot open camera")
                        if self.cap is not None:
                            self.cap.release()
                            self.cap = None
                except Exception as e:
                    print(f"[ERROR] {backend_name}: {e}")
                    if self.cap is not None:
                        self.cap.release()
                        self.cap = None
            
            print("[ERROR] All camera backends failed!")
            return False
            
        except Exception as e:
            print(f"[ERROR] Camera initialization: {e}")
            if self.cap is not None:
                self.cap.release()
                self.cap = None
            return False
    
    def change_state(self, new_state):
        """Change system state with logging."""
        if self.current_state != new_state:
            print(f"[STATE] {self.current_state} -> {new_state}")
            self.current_state = new_state
            self.state_start_time = time.time()
    
    def process_frame(self, frame):
        """Process a single frame with state machine."""
        try:
            self.frame_count += 1
            process_detection = (self.frame_count % Config.PROCESS_EVERY_N_FRAMES == 0)
            
            # Check initialization delay
            elapsed = time.time() - self.start_time
            if not self.initialized:
                if elapsed < Config.INITIAL_DELAY:
                    return frame, SystemState.SCANNING, f"Initializing... {int(Config.INITIAL_DELAY - elapsed) + 1}s", 0
                else:
                    self.initialized = True
                    self.change_state(SystemState.SCANNING)
            
            if not process_detection:
                return frame, self.current_state, self.get_status_text(), self.task_mgr.get_delay_remaining()
            
            # Detect objects (phones, laptops) with YOLO
            self.detected_objects = self.detect_objects(frame)
            
            # Detect faces
            face_rects, face_found = self.face_detector.detect_faces(frame)
            
            # Reset state
            self.face_data = {}
            
            # STATE MACHINE LOGIC
            if self.current_state == SystemState.SCANNING:
                # Looking for a face
                if face_found and len(face_rects) > 0:
                    x, y, w, h = face_rects[0]
                    face_id = f"face_{x}_{y}"
                    face_roi = frame[y:y+h, x:x+w]
                    
                    if face_roi.size > 0:
                        name, confidence = self.face_recognizer.recognize_face(face_roi, face_id)
                        
                        if name and confidence >= Config.CONFIDENCE_THRESHOLD:
                            # Face recognized - lock identity
                            self.locked_identity = name
                            self.locked_confidence = confidence
                            self.locked_face_box = (x, y, w, h)
                            self.recognition_lock_counter = Config.RECOGNITION_LOCK_FRAMES
                            
                            self.face_data = {
                                "box": (x, y, w, h),
                                "name": name,
                                "confidence": confidence,
                                "is_fraud": False
                            }
                            
                            print(f"[RECOGNIZED] Locked identity: {name} ({confidence:.2%})")
                            self.change_state(SystemState.RECOGNIZED)
                        else:
                            self.face_data = {
                                "box": (x, y, w, h),
                                "name": None,
                                "confidence": confidence,
                                "is_fraud": False
                            }
                else:
                    # Face lost - check timeout
                    if self.face_detector.face_lost_time > Config.FACE_LOST_TIMEOUT:
                        print("[WARN] Face lost for too long, resetting")
                        self.reset_session()
            
            elif self.current_state == SystemState.RECOGNIZED:
                # Identity is locked - run fraud detection
                if face_found and len(face_rects) > 0:
                    x, y, w, h = face_rects[0]
                    
                    # Use locked identity
                    self.face_data = {
                        "box": (x, y, w, h),
                        "name": self.locked_identity,
                        "confidence": self.locked_confidence,
                        "is_fraud": False
                    }
                    
                    # Decrement lock counter
                    if self.recognition_lock_counter > 0:
                        self.recognition_lock_counter -= 1
                    
                    # Check for phones/laptops FIRST
                    if self.has_fraud_objects():
                        self.is_fraud = True
                        self.fraud_reasons = ["Phone/Laptop detected in frame"]
                        self.fraud_score = 1.0
                        self.face_data["is_fraud"] = True
                        print(f"[FRAUD] Phone/Laptop detected!")
                        self.change_state(SystemState.FRAUD_DETECTED)
                    else:
                        # Get MediaPipe landmarks for fraud detection
                        rgb = cv2.cvtColor(frame, cv2.COLOR_BGR2RGB)
                        results = self.liveness_detector.face_mesh.process(rgb)
                        
                        if results.multi_face_landmarks:
                            for face_landmarks in results.multi_face_landmarks:
                                is_fraud, fraud_score, fraud_reasons = self.liveness_detector.detect_fraud(
                                    frame, (x, y, w, h), face_landmarks.landmark
                                )
                                
                                if is_fraud:
                                    self.is_fraud = True
                                    self.fraud_reasons = fraud_reasons
                                    self.fraud_score = fraud_score
                                    self.face_data["is_fraud"] = True
                                    self.change_state(SystemState.FRAUD_DETECTED)
                                else:
                                    # Fraud check passed - move to task assignment
                                    if self.recognition_lock_counter <= 0:
                                        print(f"[PROCTORING] Identity confirmed: {self.locked_identity}")
                                        self.change_state(SystemState.TASK_DELAY)
                                break
                else:
                    # Face lost during recognition
                    if self.face_detector.face_lost_time > Config.FACE_LOST_TIMEOUT:
                        print("[WARN] Face lost during recognition, resetting")
                        self.reset_session()
            
            elif self.current_state == SystemState.FRAUD_DETECTED:
                # Mark fraud and show completion screen for 3 seconds
                if self.locked_identity and not self.attendance_completed:
                    self.attendance_mgr.mark_attendance(
                        self.locked_identity, 
                        self.locked_confidence, 
                        "Fraud Detected", 
                        "N/A"
                    )
                    # Set face data for fraud completion screen
                    self.face_data = {
                        "box": self.locked_face_box,
                        "name": self.locked_identity,
                        "confidence": self.locked_confidence,
                        "is_fraud": True
                    }
                    self.attendance_completed = True
                    self.state_start_time = time.time()
                    print(f"[FRAUD] Attendance marked as FRAUD for {self.locked_identity}")
                
                # Keep showing fraud screen for 3 seconds
                if time.time() - self.state_start_time > 3.0:
                    self.reset_session()
                    self.change_state(SystemState.SCANNING)
            
            elif self.current_state == SystemState.TASK_DELAY:
                # Waiting before task starts
                if face_found and len(face_rects) > 0:
                    x, y, w, h = face_rects[0]
                    
                    self.face_data = {
                        "box": (x, y, w, h),
                        "name": self.locked_identity,
                        "confidence": self.locked_confidence,
                        "is_fraud": False
                    }
                    
                    # Assign tasks if not already assigned
                    if self.task_mgr.current_task is None:
                        tasks = self.task_mgr.assign_tasks(self.locked_identity)
                        if tasks:
                            print(f"[TASKS] Assigned {Config.TASKS_PER_STUDENT} tasks to {self.locked_identity}")
                    
                    # Check if delay is over
                    if self.task_mgr.is_task_active():
                        self.change_state(SystemState.TASK_ACTIVE)
                else:
                    if self.face_detector.face_lost_time > Config.FACE_LOST_TIMEOUT:
                        print("[WARN] Face lost during delay, resetting")
                        self.reset_session()
                        self.change_state(SystemState.SCANNING)
            
            elif self.current_state == SystemState.TASK_ACTIVE:
                # Task is active - validate
                if face_found and len(face_rects) > 0:
                    x, y, w, h = face_rects[0]
                    
                    self.face_data = {
                        "box": (x, y, w, h),
                        "name": self.locked_identity,
                        "confidence": self.locked_confidence,
                        "is_fraud": False
                    }
                    
                    # Get MediaPipe landmarks
                    rgb = cv2.cvtColor(frame, cv2.COLOR_BGR2RGB)
                    results = self.liveness_detector.face_mesh.process(rgb)
                    
                    if results.multi_face_landmarks:
                        for face_landmarks in results.multi_face_landmarks:
                            task_completed = self.validate_task(face_landmarks.landmark, frame.shape)
                            
                            if task_completed:
                                has_next, completed_task = self.task_mgr.complete_current_task()
                                print(f"[SUCCESS] Task {self.task_mgr.tasks_completed_count}/{Config.TASKS_PER_STUDENT} completed: {completed_task['name']}")
                                
                                if has_next:
                                    next_task = self.task_mgr.current_task
                                    print(f"[TASK] Next task: {next_task['name']}")
                                    self.liveness_detector.reset_task_state()
                                    self.change_state(SystemState.TASK_DELAY)
                                else:
                                    # All tasks completed
                                    print(f"[SUCCESS] All {Config.TASKS_PER_STUDENT} tasks completed!")
                                    self.attendance_mgr.mark_attendance(
                                        self.locked_identity,
                                        self.locked_confidence,
                                        "Present",
                                        "All Tasks"
                                    )
                                    self.attendance_completed = True
                                    self.change_state(SystemState.COMPLETED)
                            elif self.task_mgr.is_expired():
                                # Task timeout - allow retry for real people
                                if not self.is_fraud:
                                    print(f"[RETRY] {self.locked_identity} - Task timeout, allowing retry")
                                    # Reset tasks and reassign
                                    self.task_mgr.reset()
                                    self.liveness_detector.reset_task_state()
                                    tasks = self.task_mgr.assign_tasks(self.locked_identity)
                                    if tasks:
                                        print(f"[RETRY] New tasks assigned: {[t['name'] for t in tasks]}")
                                    self.change_state(SystemState.TASK_DELAY)
                                else:
                                    # Fraud case - mark absent
                                    print(f"[ABSENT] {self.locked_identity} - Fraud detected, task timeout")
                                    self.attendance_mgr.mark_attendance(
                                        self.locked_identity,
                                        self.locked_confidence,
                                        "Fraud Detected",
                                        self.task_mgr.current_task['name']
                                    )
                                    self.face_data = {
                                        "box": (x, y, w, h),
                                        "name": self.locked_identity,
                                        "confidence": self.locked_confidence,
                                        "is_fraud": True
                                    }
                                    self.attendance_completed = True
                                    self.change_state(SystemState.FRAUD_DETECTED)
                            break
                else:
                    if self.face_detector.face_lost_time > Config.FACE_LOST_TIMEOUT:
                        print("[WARN] Face lost during task")
                        if self.locked_identity and self.task_mgr.current_task:
                            if not self.is_fraud:
                                # Real person - allow retry
                                print(f"[RETRY] {self.locked_identity} - Face lost, allowing retry")
                                self.task_mgr.reset()
                                self.liveness_detector.reset_task_state()
                                tasks = self.task_mgr.assign_tasks(self.locked_identity)
                                if tasks:
                                    print(f"[RETRY] New tasks assigned: {[t['name'] for t in tasks]}")
                                self.change_state(SystemState.TASK_DELAY)
                            else:
                                # Fraud - mark as fraud
                                print(f"[FRAUD] {self.locked_identity} - Face lost during fraud")
                                self.attendance_mgr.mark_attendance(
                                    self.locked_identity,
                                    self.locked_confidence,
                                    "Fraud Detected",
                                    self.task_mgr.current_task['name']
                                )
                                self.face_data = {
                                    "box": self.locked_face_box,
                                    "name": self.locked_identity,
                                    "confidence": self.locked_confidence,
                                    "is_fraud": True
                                }
                                self.attendance_completed = True
                                self.change_state(SystemState.FRAUD_DETECTED)
                        else:
                            self.reset_session()
                            self.change_state(SystemState.SCANNING)
            
            elif self.current_state == SystemState.COMPLETED:
                # Attendance marked - keep showing completion screen
                if face_found and len(face_rects) > 0:
                    x, y, w, h = face_rects[0]
                    self.face_data = {
                        "box": (x, y, w, h),
                        "name": self.locked_identity,
                        "confidence": self.locked_confidence,
                        "is_fraud": False
                    }
            
            return frame, self.current_state, self.get_status_text(), self.task_mgr.get_delay_remaining()
            
        except Exception as e:
            print(f"[ERROR] Frame processing: {e}")
            import traceback
            traceback.print_exc()
            return frame, self.current_state, "Error", 0
    
    def validate_task(self, landmarks, frame_shape):
        """Validate if current task is completed."""
        try:
            if self.task_mgr.current_task is None or not self.task_mgr.is_task_active():
                return False
            
            task_type = self.task_mgr.current_task["type"]
            h, w = frame_shape[:2]
            
            result = False
            
            if task_type == "blink":
                result = self.liveness_detector.detect_blink(landmarks, w, h)
                if result:
                    print(f"[VALIDATE] Blink task COMPLETED")
            
            elif task_type == "smile":
                result = self.liveness_detector.detect_smile(landmarks, w, h)
                if result:
                    print(f"[VALIDATE] Smile task COMPLETED")
            
            elif task_type == "head_turn":
                direction = self.liveness_detector.detect_head_turn(landmarks, w, h)
                task_name = self.task_mgr.current_task["name"]
                if "Left" in task_name:
                    result = direction == "left"
                elif "Right" in task_name:
                    result = direction == "right"
                if result:
                    print(f"[VALIDATE] Turn {direction} task COMPLETED")
            
            elif task_type == "head_vertical":
                direction = self.liveness_detector.detect_head_vertical(landmarks, w, h)
                task_name = self.task_mgr.current_task["name"]
                if "Up" in task_name:
                    result = direction == "up"
                elif "Down" in task_name:
                    result = direction == "down"
                if result:
                    print(f"[VALIDATE] Look {direction} task COMPLETED")
            
            return result
            
        except Exception as e:
            print(f"[ERROR] Task validation: {e}")
            return False
    
    def get_status_text(self):
        """Get status text based on current state."""
        if self.current_state == SystemState.SCANNING:
            return "Scanning for face..."
        elif self.current_state == SystemState.RECOGNIZED:
            return f"Recognized: {self.locked_identity}"
        elif self.current_state == SystemState.FRAUD_DETECTED:
            return f"FRAUD: {self.locked_identity}"
        elif self.current_state == SystemState.TASK_DELAY:
            return f"Get Ready... {int(self.task_mgr.get_delay_remaining()) + 1}s"
        elif self.current_state == SystemState.TASK_ACTIVE:
            completed = self.task_mgr.tasks_completed_count
            total = Config.TASKS_PER_STUDENT
            return f"Task {completed+1}/{total}: {self.task_mgr.current_task['name']}"
        elif self.current_state == SystemState.COMPLETED:
            return f"ATTENDANCE MARKED: {self.locked_identity}"
        elif self.current_state == SystemState.ABSENT:
            return f"ABSENT: {self.locked_identity}"
        return "Processing..."
    
    def detect_objects(self, frame):
        """Detect objects using YOLO."""
        try:
            results = self.yolo_model(frame, verbose=False)
            objects = []
            for result in results:
                boxes = result.boxes
                if boxes is not None:
                    for box in boxes:
                        class_id = int(box.cls[0])
                        class_name = self.yolo_model.names[class_id]
                        confidence = float(box.conf[0])
                        if confidence > Config.YOLO_CONFIDENCE:
                            objects.append(class_name)
            return objects
        except Exception as e:
            print(f"[ERROR] Object detection: {e}")
            return []
    
    def has_fraud_objects(self):
        """Check if any fraud objects (phone, laptop) are detected."""
        for obj in self.detected_objects:
            if obj.lower() in Config.FRAUD_OBJECTS:
                return True
        return False
    
    def reset_session(self):
        """Reset current session."""
        self.locked_identity = None
        self.locked_confidence = 0.0
        self.locked_face_box = None
        self.recognition_lock_counter = 0
        self.face_data = {}
        self.is_fraud = False
        self.fraud_reasons = []
        self.attendance_completed = False
        self.detected_objects = []
        self.task_mgr.reset()
        self.liveness_detector.reset()
        self.face_recognizer.temporal_buffers.clear()
        self.face_detector.reset()
        print("[INFO] Session reset")
    
    def handle_keyboard(self, key):
        """Handle keyboard input."""
        try:
            if key == ord('q') or key == ord('Q'):
                return False
            elif key == ord('r') or key == ord('R'):
                self.reset_session()
                self.change_state(SystemState.SCANNING)
                print("[INFO] Session reset")
            elif key == ord('c') or key == ord('C'):
                self.reset_session()
                self.change_state(SystemState.SCANNING)
                print("[INFO] Session cleared")
            return True
        except Exception as e:
            print(f"[ERROR] Keyboard handling: {e}")
            return True
    
    def run(self):
        """Main run loop."""
        if not self.initialize_camera():
            print("[FATAL] Cannot start without camera")
            print("[INFO] Please check:")
            print("  1. Camera is connected")
            print("  2. No other app is using the camera")
            print("  3. Camera permissions are granted")
            return
        
        self.running = True
        print("\n" + "="*60)
        print(" "*15 + "AI ATTENDANCE SYSTEM v4.0")
        print(" "*10 + "Proctoring Mode - Stable Identity")
        print("="*60)
        print("Features:")
        print("  - Face Recognition (85% threshold)")
        print("  - Multi-Cue Fraud Detection")
        print("  - Liveness Tasks (20s timeout)")
        print("  - Real-time Attendance Marking")
        print("  - Stable Identity Locking")
        print("\nControls:")
        print("  Q - Quit")
        print("  R - Reset Session")
        print("  C - Clear Session")
        print("="*60 + "\n")
        
        empty_frame_count = 0
        
        try:
            while self.running:
                ret, frame = self.cap.read()
                if not ret or frame is None:
                    empty_frame_count += 1
                    if empty_frame_count >= 10:
                        print("[WARN] Reconnecting camera...")
                        if self.initialize_camera():
                            empty_frame_count = 0
                        else:
                            time.sleep(2)
                    continue
                else:
                    empty_frame_count = 0
                
                # Process frame
                frame, state, status_text, delay_remaining = self.process_frame(frame)
                
                # Draw UI
                frame = self.ui_renderer.draw_frame(
                    frame, self.face_data, state, status_text, self.task_mgr,
                    self.task_mgr.get_time_remaining() if self.task_mgr.current_task else 0,
                    delay_remaining,
                    self.attendance_completed
                )
                
                # Show frame (fullscreen style)
                cv2.namedWindow("AI Attendance System", cv2.WINDOW_NORMAL)
                cv2.setWindowProperty("AI Attendance System", cv2.WND_PROP_FULLSCREEN, 
                                     cv2.WINDOW_FULLSCREEN)
                cv2.imshow("AI Attendance System", frame)
                
                # Handle keyboard
                key = cv2.waitKey(1) & 0xFF
                if key != 255:
                    self.running = self.handle_keyboard(key)
        
        except KeyboardInterrupt:
            print("\n[INFO] Interrupted by user")
        except Exception as e:
            print(f"[ERROR] Main loop error: {e}")
            import traceback
            traceback.print_exc()
        finally:
            self.cleanup()
    
    def cleanup(self):
        """Cleanup resources."""
        try:
            self.running = False
            if self.cap is not None:
                self.cap.release()
                self.cap = None
            cv2.destroyAllWindows()
            print("[OK] System shutdown complete")
        except Exception as e:
            print(f"[ERROR] Cleanup: {e}")


# ============================================================================
# ENTRY POINT
# ============================================================================
def main():
    """Main entry point."""
    print("\n" + "="*60)
    print(" "*15 + "AI ATTENDANCE SYSTEM v4.0")
    print(" "*10 + "Proctoring Mode - Stable Identity")
    print("="*60 + "\n")
    
    print("[CHECK] Checking dependencies...")
    
    required_files = [
        Config.FACE_MODEL_PATH,
        Config.LABEL_ENCODER_PATH
    ]
    
    missing = [f for f in required_files if not os.path.exists(f)]
    
    if missing:
        print("[WARN] Missing files:")
        for f in missing:
            print(f"  - {f}")
        print("[INFO] System will run with limited functionality\n")
    else:
        print("[OK] All model files found\n")
    
    system = AttendanceSystem()
    system.run()


if __name__ == "__main__":
    main()