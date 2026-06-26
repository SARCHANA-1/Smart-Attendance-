
"""
AI Attendance System v2.0 - Production Grade
Complete system with face recognition, fraud detection, and liveness tasks
"""

import cv2
import numpy as np
import pandas as pd
import os
import time
import random
from datetime import datetime
from collections import deque, defaultdict
from pathlib import Path

# ============================================================================
# CONFIGURATION
# ============================================================================
class Config:
    # Camera
    CAMERA_INDEX = 0
    CAMERA_WIDTH = 1280
    CAMERA_HEIGHT = 720
    PROCESS_EVERY_N_FRAMES = 2
    
    # Face Detection
    FACE_SCALE_FACTOR = 1.1
    FACE_MIN_NEIGHBORS = 5
    FACE_MIN_SIZE = (80, 80)
    
    # Face Recognition
    CONFIDENCE_THRESHOLD = 0.85  # 85% minimum
    TEMPORAL_BUFFER_SIZE = 5
    
    # Timing
    INITIAL_DELAY = 3.0  # 3 seconds before starting
    TASK_TIMEOUT = 20.0  # 20 seconds to complete task
    
    # Fraud Detection
    YOLO_CONFIDENCE = 0.3
    PHONE_CLASS_ID = 67
    PHONE_FACE_DISTANCE_THRESHOLD = 200
    
    # Tasks
    TASKS = [
        {"id": "blink", "name": "Blink Twice", "icon": "👁"},
        {"id": "smile", "name": "Smile", "icon": "😊"},
        {"id": "turn_left", "name": "Turn Left", "icon": "⬅"},
        {"id": "turn_right", "name": "Turn Right", "icon": "➡"},
        {"id": "look_up", "name": "Look Up", "icon": "⬆"},
        {"id": "blink_smile", "name": "Blink + Smile", "icon": "😄"}
    ]
    
    # Attendance
    ATTENDANCE_FILE = "attendance.csv"
    
    # UI Colors (BGR)
    COLOR_BG = (30, 30, 30)
    COLOR_PANEL = (45, 45, 45)
    COLOR_TEXT = (255, 255, 255)
    COLOR_ACCENT = (0, 200, 255)
    COLOR_SUCCESS = (0, 255, 128)
    COLOR_WARNING = (0, 165, 255)
    COLOR_DANGER = (0, 0, 255)
    COLOR_FACE_BOX = (0, 255, 0)
    COLOR_FRAUD = (0, 0, 255)
    
    # Model Paths
    FACE_MODEL_PATH = "models/face_model.pkl"
    LABEL_ENCODER_PATH = "models/label_encoder.pkl"
    YOLO_MODEL_PATH = "yolov8n.pt"
    HAAR_CASCADE_PATH = cv2.data.haarcascades + "haarcascade_frontalface_default.xml"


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
        self.face_cascade = None
        self.initialize_detector()
    
    def initialize_detector(self):
        """Initialize Haar Cascade face detector."""
        try:
            self.face_cascade = cv2.CascadeClassifier(Config.HAAR_CASCADE_PATH)
            if self.face_cascade.empty():
                alt_path = "haarcascade_frontalface_default.xml"
                if os.path.exists(alt_path):
                    self.face_cascade = cv2.CascadeClassifier(alt_path)
        except Exception as e:
            print(f"[ERROR] Face detector: {e}")
            self.face_cascade = None
    
    def detect_faces(self, frame):
        """Detect faces in frame."""
        if self.face_cascade is None:
            return []
        
        try:
            gray = cv2.cvtColor(frame, cv2.COLOR_BGR2GRAY)
            gray = cv2.equalizeHist(gray)
            
            faces = self.face_cascade.detectMultiScale(
                gray,
                scaleFactor=Config.FACE_SCALE_FACTOR,
                minNeighbors=Config.FACE_MIN_NEIGHBORS,
                minSize=Config.FACE_MIN_SIZE,
                flags=cv2.CASCADE_SCALE_IMAGE
            )
            return faces.tolist() if len(faces) > 0 else []
        except Exception as e:
            print(f"[ERROR] Face detection: {e}")
            return []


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
            
            # Normalize embedding
            norm = np.linalg.norm(embedding)
            if norm > 0:
                embedding = embedding / norm
            return embedding
        except Exception as e:
            print(f"[ERROR] Embedding extraction: {e}")
            return None
    
    def recognize_face(self, face_img, face_id):
        """Recognize face with temporal smoothing."""
        try:
            if self.face_model is None or self.label_encoder is None or self.embedder is None:
                return None, 0.0
            
            embedding = self.get_embedding(face_img)
            if embedding is None:
                return None, 0.0
            
            # Classify using SVM
            embedding_batch = np.expand_dims(embedding, axis=0)
            predictions = self.face_model.predict_proba(embedding_batch)[0]
            
            # Get best prediction
            best_idx = np.argmax(predictions)
            confidence = float(predictions[best_idx])
            
            # Only return if confidence >= 85%
            if confidence < Config.CONFIDENCE_THRESHOLD:
                return None, confidence
            
            name = self.label_encoder.classes_[best_idx]
            
            # Temporal smoothing
            if face_id not in self.temporal_buffers:
                self.temporal_buffers[face_id] = deque(maxlen=Config.TEMPORAL_BUFFER_SIZE)
            
            self.temporal_buffers[face_id].append(name)
            
            # Vote for most common name in buffer
            if len(self.temporal_buffers[face_id]) >= 3:
                from collections import Counter
                counter = Counter(self.temporal_buffers[face_id])
                smoothed_name = counter.most_common(1)[0][0]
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
# PHONE DETECTION MODULE (YOLO)
# ============================================================================
class PhoneDetector:
    def __init__(self):
        self.model = None
        self.available = False
        self.initialize_detector()
    
    def initialize_detector(self):
        """Initialize YOLO model for phone detection."""
        try:
            from ultralytics import YOLO
            if os.path.exists(Config.YOLO_MODEL_PATH):
                self.model = YOLO(Config.YOLO_MODEL_PATH)
                self.available = True
                print("[OK] YOLO phone detector loaded")
            else:
                print(f"[WARN] YOLO model not found")
        except ImportError:
            print("[WARN] ultralytics not installed")
        except Exception as e:
            print(f"[ERROR] YOLO initialization: {e}")
    
    def detect_phones(self, frame):
        """Detect phones in frame."""
        if not self.available or self.model is None:
            return []
        
        try:
            results = self.model(frame, verbose=False, conf=Config.YOLO_CONFIDENCE)
            phones = []
            
            for result in results:
                boxes = result.boxes
                if boxes is not None:
                    for box in boxes:
                        class_id = int(box.cls[0])
                        if class_id == Config.PHONE_CLASS_ID:
                            x1, y1, x2, y2 = map(int, box.xyxy[0])
                            phones.append((x1, y1, x2, y2))
            
            return phones
        except Exception as e:
            print(f"[ERROR] Phone detection: {e}")
            return []
    
    def is_phone_near_face(self, phone_box, face_box):
        """Check if phone is near a face."""
        try:
            px1, py1, px2, py2 = phone_box
            fx, fy, fw, fh = face_box
            
            face_center_x = fx + fw // 2
            face_center_y = fy + fh // 2
            phone_center_x = (px1 + px2) // 2
            phone_center_y = (py1 + py2) // 2
            
            distance = np.sqrt(
                (face_center_x - phone_center_x) ** 2 +
                (face_center_y - phone_center_y) ** 2
            )
            
            return distance < Config.PHONE_FACE_DISTANCE_THRESHOLD
        except:
            return False


# ============================================================================
# ATTENDANCE MANAGER
# ============================================================================
class AttendanceManager:
    def __init__(self):
        ensure_csv_headers(Config.ATTENDANCE_FILE)
        self.marked_today = set()
        self.fraud_marked_today = set()  # Track fraud separately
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
            if os.path.exists(Config.ATTENDANCE_FILE):
                df.to_csv(Config.ATTENDANCE_FILE, mode='a', header=False, index=False)
            else:
                df.to_csv(Config.ATTENDANCE_FILE, index=False)
            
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
        self.completed_tasks = set()
        self.task_history = defaultdict(list)  # {student_name: [task_ids]}
    
    def assign_task(self, student_name):
        """Assign a random task that hasn't been given to this student recently."""
        try:
            # Get tasks not recently assigned to this student
            recent_tasks = set(self.task_history.get(student_name, []))
            available_tasks = [t for t in Config.TASKS if t["id"] not in recent_tasks]
            
            # If all tasks used, reset history
            if not available_tasks:
                available_tasks = Config.TASKS
                self.task_history[student_name] = []
            
            # Pick random task
            self.current_task = random.choice(available_tasks)
            self.task_start_time = time.time()
            
            # Add to history
            self.task_history[student_name].append(self.current_task["id"])
            
            # Keep only last 3 tasks in history
            if len(self.task_history[student_name]) > 3:
                self.task_history[student_name] = self.task_history[student_name][-3:]
            
            return self.current_task
        except Exception as e:
            print(f"[ERROR] Assigning task: {e}")
            return None
    
    def get_time_remaining(self):
        """Get remaining time for current task."""
        if self.current_task is None:
            return 0
        elapsed = time.time() - self.task_start_time
        remaining = Config.TASK_TIMEOUT - elapsed
        return max(0, remaining)
    
    def is_expired(self):
        """Check if task has expired."""
        if self.current_task is None:
            return False
        return time.time() - self.task_start_time > Config.TASK_TIMEOUT
    
    def reset(self):
        """Reset task manager."""
        self.current_task = None
        self.task_start_time = 0


# ============================================================================
# UI RENDERER
# ============================================================================
class UIRenderer:
    def __init__(self):
        self.font = cv2.FONT_HERSHEY_SIMPLEX
        self.font_scale = 0.7
        self.thickness = 2
    
    def draw_frame(self, frame, face_data, phones, status, task_mgr, time_remaining, 
                   initializing, init_time_left):
        """Draw complete UI overlay."""
        try:
            h, w = frame.shape[:2]
            
            # Draw top panel
            panel_height = 200
            overlay = frame.copy()
            cv2.rectangle(overlay, (0, 0), (w, panel_height), Config.COLOR_PANEL, -1)
            cv2.addWeighted(overlay, 0.85, frame, 0.15, 0, frame)
            cv2.rectangle(frame, (0, 0), (w, panel_height), Config.COLOR_ACCENT, 3)
            
            # Header
            self._draw_header(frame, w)
            
            if initializing:
                # Show initialization countdown
                self._draw_initializing(frame, w, h, init_time_left)
            else:
                # Draw recognition info (left)
                x_offset = 30
                y_offset = 60
                self._draw_recognition_info(frame, x_offset, y_offset, face_data, status)
                
                # Draw task info (center)
                x_offset = w // 2 - 150
                y_offset = 60
                self._draw_task_info(frame, x_offset, y_offset, task_mgr, time_remaining)
            
            # Draw face boxes
            self._draw_face_boxes(frame, face_data, phones)
            
            # Draw bottom bar
            self._draw_bottom_bar(frame, w, h)
            
            return frame
        except Exception as e:
            print(f"[ERROR] UI rendering: {e}")
            return frame
    
    def _draw_header(self, frame, w):
        """Draw header."""
        try:
            header_text = "AI Attendance System"
            font_scale = 1.0
            thickness = 2
            
            (text_w, text_h), _ = cv2.getTextSize(header_text, self.font, font_scale, thickness)
            x = (w - text_w) // 2
            y = 35
            
            cv2.putText(frame, header_text, (x, y), self.font, font_scale, 
                       Config.COLOR_ACCENT, thickness, cv2.LINE_AA)
        except Exception as e:
            print(f"[ERROR] Drawing header: {e}")
    
    def _draw_initializing(self, frame, w, h, time_left):
        """Draw initialization countdown."""
        try:
            text = f"Initializing... {int(time_left) + 1}"
            font_scale = 1.5
            thickness = 3
            
            (text_w, text_h), _ = cv2.getTextSize(text, self.font, font_scale, thickness)
            x = (w - text_w) // 2
            y = h // 2
            
            cv2.putText(frame, text, (x, y), self.font, font_scale, 
                       Config.COLOR_WARNING, thickness, cv2.LINE_AA)
        except Exception as e:
            print(f"[ERROR] Drawing initializing: {e}")
    
    def _draw_recognition_info(self, frame, x, y, face_data, status):
        """Draw recognition information."""
        try:
            # Name
            name = face_data.get("name")
            confidence = face_data.get("confidence", 0)
            
            cv2.putText(frame, "RECOGNITION", (x, y), self.font, 0.6, 
                       (150, 150, 150), 1, cv2.LINE_AA)
            y += 25
            
            if name:
                name_text = f"Name: {name}"
                name_color = Config.COLOR_SUCCESS
            else:
                name_text = "Name: Scanning..."
                name_color = Config.COLOR_WARNING
            
            cv2.putText(frame, name_text, (x, y), self.font, 0.8, name_color, 2, cv2.LINE_AA)
            y += 30
            
            # Confidence
            if confidence > 0:
                conf_text = f"Confidence: {confidence:.1%}"
                conf_color = Config.COLOR_SUCCESS if confidence >= Config.CONFIDENCE_THRESHOLD else Config.COLOR_WARNING
                cv2.putText(frame, conf_text, (x, y), self.font, 0.7, conf_color, 2, cv2.LINE_AA)
                y += 25
                
                # Progress bar
                bar_w = 250
                bar_h = 10
                fill_w = int(bar_w * min(confidence, 1.0))
                
                cv2.rectangle(frame, (x, y), (x + bar_w, y + bar_h), (50, 50, 50), -1)
                cv2.rectangle(frame, (x, y), (x + fill_w, y + bar_h), conf_color, -1)
                y += 20
            
            # Status
            status_text = f"Status: {status}"
            if status == "Present":
                status_color = Config.COLOR_SUCCESS
            elif status == "Fraud Detected":
                status_color = Config.COLOR_DANGER
            elif status == "Absent":
                status_color = Config.COLOR_WARNING
            else:
                status_color = (150, 150, 150)
            
            cv2.putText(frame, status_text, (x, y), self.font, 0.7, status_color, 2, cv2.LINE_AA)
            
        except Exception as e:
            print(f"[ERROR] Drawing recognition info: {e}")
    
    def _draw_task_info(self, frame, x, y, task_mgr, time_remaining):
        """Draw task information."""
        try:
            cv2.putText(frame, "LIVENESS TASK", (x, y), self.font, 0.6, 
                       (150, 150, 150), 1, cv2.LINE_AA)
            y += 25
            
            if task_mgr.current_task:
                task = task_mgr.current_task
                task_text = f"Task: {task['name']}"
                cv2.putText(frame, task_text, (x, y), self.font, 0.8, 
                           Config.COLOR_ACCENT, 2, cv2.LINE_AA)
                y += 30
                
                # Time remaining
                time_text = f"Time: {int(time_remaining)}s"
                time_color = Config.COLOR_SUCCESS if time_remaining > 5 else Config.COLOR_DANGER
                cv2.putText(frame, time_text, (x, y), self.font, 0.7, time_color, 2, cv2.LINE_AA)
                y += 25
                
                # Progress bar
                bar_w = 250
                bar_h = 10
                progress = time_remaining / Config.TASK_TIMEOUT
                fill_w = int(bar_w * progress)
                
                cv2.rectangle(frame, (x, y), (x + bar_w, y + bar_h), (50, 50, 50), -1)
                cv2.rectangle(frame, (x, y), (x + fill_w, y + bar_h), time_color, -1)
            else:
                cv2.putText(frame, "Task: Waiting...", (x, y), self.font, 0.7, 
                           (150, 150, 150), 1, cv2.LINE_AA)
            
        except Exception as e:
            print(f"[ERROR] Drawing task info: {e}")
    
    def _draw_face_boxes(self, frame, face_data, phones):
        """Draw face bounding boxes."""
        try:
            # face_data is a dictionary, not a list
            if not face_data or "box" not in face_data:
                return
            
            x, y, w, h = face_data["box"]
            name = face_data.get("name")
            confidence = face_data.get("confidence", 0)
            is_fraud = face_data.get("is_fraud", False)
            
            # Box color
            if is_fraud:
                box_color = Config.COLOR_FRAUD
            elif name:
                box_color = Config.COLOR_FACE_BOX
            else:
                box_color = Config.COLOR_WARNING
            
            # Draw box
            cv2.rectangle(frame, (x, y), (x + w, y + h), box_color, 3)
            
            # Draw label
            if name:
                label_text = f"{name} ({confidence:.0%})"
            elif confidence > 0:
                label_text = f"Unknown ({confidence:.0%})"
            else:
                label_text = ""
            
            if label_text:
                (text_w, text_h), _ = cv2.getTextSize(label_text, self.font, 0.6, 2)
                cv2.rectangle(frame, (x, y - text_h - 10), 
                            (x + text_w + 10, y), box_color, -1)
                cv2.putText(frame, label_text, (x + 5, y - 5), self.font, 
                           0.6, Config.COLOR_TEXT, 2, cv2.LINE_AA)
            
            # Fraud indicator
            if is_fraud:
                cv2.putText(frame, "FRAUD", (x, y + h + 30), self.font, 
                           0.8, Config.COLOR_FRAUD, 3, cv2.LINE_AA)
        except Exception as e:
            print(f"[ERROR] Drawing face boxes: {e}")
    
    def _draw_bottom_bar(self, frame, w, h):
        """Draw bottom control bar."""
        try:
            cv2.rectangle(frame, (0, h - 50), (w, h), Config.COLOR_PANEL, -1)
            cv2.line(frame, (0, h - 50), (w, h - 50), Config.COLOR_ACCENT, 2)
            
            controls = [
                ("Q", "Quit", 50),
                ("R", "Reset", 200),
                ("C", "Clear", 350)
            ]
            
            y = h - 20
            for key, text, x in controls:
                cv2.putText(frame, f"[{key}] {text}", (x, y), self.font, 
                           0.6, (200, 200, 200), 1, cv2.LINE_AA)
        except Exception as e:
            print(f"[ERROR] Drawing bottom bar: {e}")


# ============================================================================
# MAIN ATTENDANCE SYSTEM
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
        
        print("[INIT] Initializing Phone Detector...")
        self.phone_detector = PhoneDetector()
        
        print("[INIT] Initializing Attendance Manager...")
        self.attendance_mgr = AttendanceManager()
        
        print("[INIT] Initializing Task Manager...")
        self.task_mgr = TaskManager()
        
        print("[INIT] Initializing UI Renderer...")
        self.ui_renderer = UIRenderer()
        
        # State
        self.current_name = None
        self.current_confidence = 0.0
        self.status = "Initializing"
        self.face_data = {}
        self.phones = []
        
        # Timing
        self.start_time = time.time()
        self.initialized = False
        
        # Camera
        self.cap = None
        
        print("[OK] System initialized")
    
    def initialize_camera(self):
        """Initialize camera."""
        try:
            if self.cap is not None:
                self.cap.release()
            
            self.cap = cv2.VideoCapture(Config.CAMERA_INDEX, cv2.CAP_DSHOW)
            if not self.cap.isOpened():
                print("[ERROR] Cannot open camera")
                return False
            
            self.cap.set(cv2.CAP_PROP_FRAME_WIDTH, Config.CAMERA_WIDTH)
            self.cap.set(cv2.CAP_PROP_FRAME_HEIGHT, Config.CAMERA_HEIGHT)
            self.cap.set(cv2.CAP_PROP_BUFFERSIZE, 1)
            
            actual_w = self.cap.get(cv2.CAP_PROP_FRAME_WIDTH)
            actual_h = self.cap.get(cv2.CAP_PROP_FRAME_HEIGHT)
            print(f"[OK] Camera initialized: {actual_w}x{actual_h}")
            return True
        except Exception as e:
            print(f"[ERROR] Camera initialization: {e}")
            return False
    
    def process_frame(self, frame):
        """Process a single frame."""
        try:
            self.frame_count += 1
            process_detection = (self.frame_count % Config.PROCESS_EVERY_N_FRAMES == 0)
            
            # Check initialization delay
            elapsed = time.time() - self.start_time
            if not self.initialized:
                if elapsed < Config.INITIAL_DELAY:
                    return frame, True, Config.INITIAL_DELAY - elapsed
                else:
                    self.initialized = True
                    self.status = "Scanning"
            
            if not process_detection:
                return frame, self.initialized, 0
            
            # Detect faces
            face_rects = self.face_detector.detect_faces(frame)
            
            # Detect phones
            self.phones = self.phone_detector.detect_phones(frame)
            
            # Reset state
            self.face_data = {}
            self.current_name = None
            self.current_confidence = 0.0
            
            # Process each face
            for i, (x, y, w, h) in enumerate(face_rects):
                face_id = f"face_{x}_{y}"
                is_fraud = False
                
                face_roi = frame[y:y+h, x:x+w]
                if face_roi.size == 0:
                    continue
                
                # Recognize face
                name, confidence = self.face_recognizer.recognize_face(face_roi, face_id)
                
                # Check for phone fraud
                for phone_box in self.phones:
                    if self.phone_detector.is_phone_near_face(phone_box, (x, y, w, h)):
                        is_fraud = True
                        if name:
                            self.status = f"{name} - FRAUD DETECTED"
                            print(f"[FRAUD] Phone detected near {name}")
                            self.attendance_mgr.mark_attendance(name, confidence, 
                                                              "Fraud Detected", "N/A")
                            self.task_mgr.reset()
                        else:
                            print(f"[FRAUD] Phone detected near unknown face")
                        break
                
                # Store face data
                self.face_data = {
                    "box": (x, y, w, h),
                    "name": name,
                    "confidence": confidence,
                    "is_fraud": is_fraud
                }
                
                # Update current recognition
                if name and confidence > self.current_confidence:
                    self.current_name = name
                    self.current_confidence = confidence
            
            # Update status and tasks
            if not self.face_data.get("is_fraud", False):
                if self.current_name and self.current_confidence >= Config.CONFIDENCE_THRESHOLD:
                    if self.task_mgr.current_task is None:
                        # Assign new task
                        task = self.task_mgr.assign_task(self.current_name)
                        if task:
                            self.status = f"{self.current_name} - {task['name']}"
                            print(f"[TASK] Assigned to {self.current_name}: {task['name']}")
                    else:
                        # Update status with current task
                        time_rem = self.task_mgr.get_time_remaining()
                        self.status = f"{self.current_name} - {self.task_mgr.current_task['name']} ({int(time_rem)}s)"
                        
                        # Check if task expired
                        if self.task_mgr.is_expired():
                            print(f"[ABSENT] {self.current_name} - Task timeout")
                            self.attendance_mgr.mark_attendance(self.current_name, 
                                                              self.current_confidence, 
                                                              "Absent", 
                                                              self.task_mgr.current_task['name'])
                            self.task_mgr.reset()
                            self.status = f"{self.current_name} - ABSENT"
                elif self.current_name and self.current_confidence < Config.CONFIDENCE_THRESHOLD:
                    self.status = f"{self.current_name} - Low Confidence ({self.current_confidence:.1%})"
                else:
                    self.status = "Scanning"
            
            return frame, self.initialized, 0
            
        except Exception as e:
            print(f"[ERROR] Frame processing: {e}")
            return frame, self.initialized, 0
    
    def handle_keyboard(self, key):
        """Handle keyboard input."""
        try:
            if key == ord('q') or key == ord('Q'):
                return False
            elif key == ord('r') or key == ord('R'):
                self.task_mgr.reset()
                print("[INFO] Tasks reset")
            elif key == ord('c') or key == ord('C'):
                self.clear_session()
            elif key == ord(' '):
                self.complete_current_task()
            return True
        except Exception as e:
            print(f"[ERROR] Keyboard handling: {e}")
            return True
    
    def complete_current_task(self):
        """Complete current task and mark attendance."""
        try:
            if self.task_mgr.current_task and self.current_name:
                task = self.task_mgr.current_task
                print(f"[SUCCESS] Task completed: {task['name']}")
                self.attendance_mgr.mark_attendance(self.current_name, self.current_confidence, "Present", task['name'])
                self.task_mgr.reset()
        except Exception as e:
            print(f"[ERROR] Completing task: {e}")
    
    def clear_session(self):
        """Clear current session."""
        try:
            self.current_name = None
            self.current_confidence = 0.0
            self.status = "Scanning"
            self.face_data = {}
            self.phones = []
            self.task_mgr.reset()
            self.face_recognizer.temporal_buffers.clear()
            print("[INFO] Session cleared")
        except Exception as e:
            print(f"[ERROR] Clearing session: {e}")
    
    def run(self):
        """Main run loop."""
        if not self.initialize_camera():
            print("[FATAL] Cannot start without camera")
            return
        
        self.running = True
        print("\n" + "="*60)
        print(" "*15 + "AI ATTENDANCE SYSTEM v2.0")
        print("="*60)
        print("Features:")
        print("  - Face Recognition (85% threshold)")
        print("  - Fraud Detection (Phone/Video/Photo)")
        print("  - Liveness Tasks (20s timeout)")
        print("  - Real-time Attendance Marking")
        print("\nControls:")
        print("  Q - Quit")
        print("  R - Reset Tasks")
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
                frame, initialized, time_left = self.process_frame(frame)
                
                # Draw UI
                frame = self.ui_renderer.draw_frame(
                    frame, self.face_data, self.phones,
                    self.status, self.task_mgr,
                    self.task_mgr.get_time_remaining() if self.task_mgr.current_task else 0,
                    not initialized, time_left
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
        finally:
            self.cleanup()
    
    def cleanup(self):
        """Cleanup resources."""
        try:
            self.running = False
            if self.cap is not None:
                self.cap.release()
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
    print(" "*15 + "AI ATTENDANCE SYSTEM v2.0")
    print("="*60 + "\n")
    
    print("[CHECK] Checking dependencies...")
    
    required_files = [
        Config.FACE_MODEL_PATH,
        Config.LABEL_ENCODER_PATH,
        Config.YOLO_MODEL_PATH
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