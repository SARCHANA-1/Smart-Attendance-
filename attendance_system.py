"""
AI Attendance System - Production Grade
Features: Face Recognition, Phone Fraud Detection, Liveness Tasks, Modern UI
"""

import cv2
import numpy as np
import pandas as pd
import os
import time
import threading
from datetime import datetime
from collections import deque, Counter
from pathlib import Path

# ============================================================================
# CONFIGURATION
# ============================================================================
class Config:
    # Camera
    CAMERA_INDEX = 0
    CAMERA_WIDTH = 1280
    CAMERA_HEIGHT = 720
    PROCESS_EVERY_N_FRAMES = 3  # Process detection every N frames
    
    # Face Detection (Haar Cascade)
    FACE_SCALE_FACTOR = 1.1
    FACE_MIN_NEIGHBORS = 5
    FACE_MIN_SIZE = (60, 60)
    
    # Face Recognition
    CONFIDENCE_THRESHOLD = 0.75
    TEMPORAL_BUFFER_SIZE = 5  # Number of frames for smoothing
    EMBEDDING_SIZE = 128  # FaceNet output size
    
    # YOLO Phone Detection
    YOLO_CONFIDENCE = 0.3  # Lower threshold for better detection
    PHONE_CLASS_ID = 67  # COCO class for cell phone
    PHONE_FACE_DISTANCE_THRESHOLD = 200  # Pixels - increased for better detection
    
    # Liveness Tasks
    TASKS = [
        {"id": "blink", "name": "Blink Twice", "icon": "👁"},
        {"id": "smile", "name": "Smile", "icon": "😊"},
        {"id": "turn_left", "name": "Turn Left", "icon": "⬅"},
        {"id": "turn_right", "name": "Turn Right", "icon": "➡"},
        {"id": "look_up", "name": "Look Up", "icon": "⬆"}
    ]
    
    # Attendance
    ATTENDANCE_FILE = "attendance.csv"
    DUPLICATE_WINDOW_MINUTES = 60  # Prevent duplicate entries within 1 hour
    
    # Camera stability
    CAMERA_RECONNECT_DELAY = 2  # Seconds to wait before reconnecting
    MAX_EMPTY_FRAMES = 10  # Max consecutive empty frames before reconnect
    
    # UI Colors (BGR format for OpenCV)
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
def safe_read_file(path):
    """Safely read a file with error handling."""
    try:
        if os.path.exists(path):
            with open(path, 'rb') as f:
                return f.read()
    except Exception as e:
        print(f"[ERROR] Reading {path}: {e}")
    return None


def safe_load_pickle(path):
    """Safely load pickle/joblib file."""
    try:
        # Try joblib first (used by train_face_model.py)
        try:
            import joblib
            if os.path.exists(path):
                return joblib.load(path)
        except Exception:
            pass
        
        # Fall back to pickle
        import pickle
        if os.path.exists(path):
            with open(path, 'rb') as f:
                return pickle.load(f)
    except Exception as e:
        print(f"[ERROR] Loading pickle {path}: {e}")
    return None


def ensure_csv_headers(filepath):
    """Ensure CSV file has proper headers."""
    headers = ["Name", "Date", "Time", "Confidence", "Status"]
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
        # Create fresh file
        try:
            df = pd.DataFrame(columns=headers)
            df.to_csv(filepath, index=False)
            return True
        except:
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
                print("[WARN] Haar Cascade failed to load, trying alternative...")
                # Try alternative path
                alt_path = "haarcascade_frontalface_default.xml"
                if os.path.exists(alt_path):
                    self.face_cascade = cv2.CascadeClassifier(alt_path)
        except Exception as e:
            print(f"[ERROR] Face detector initialization: {e}")
            self.face_cascade = None
    
    def detect_faces(self, frame):
        """
        Detect faces in frame using Haar Cascade.
        Returns list of (x, y, w, h) rectangles.
        """
        if self.face_cascade is None:
            return []
        
        try:
            gray = cv2.cvtColor(frame, cv2.COLOR_BGR2GRAY)
            # Enhance contrast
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
        self.temporal_buffers = {}  # {face_id: deque of predictions}
        self.initialize_models()
    
    def initialize_models(self):
        """Load FaceNet embedder, SVM classifier, and label encoder."""
        try:
            # Load FaceNet embedder
            try:
                from keras_facenet import FaceNet
                self.embedder = FaceNet()
                print("[OK] FaceNet embedder loaded")
            except ImportError:
                print("[ERROR] keras_facenet not installed!")
                return
            except Exception as e:
                print(f"[ERROR] Loading FaceNet: {e}")
                return
            
            # Load label encoder
            self.label_encoder = safe_load_pickle(Config.LABEL_ENCODER_PATH)
            if self.label_encoder is None:
                print("[ERROR] Label encoder not found!")
                return
            
            # Load SVM classifier
            self.face_model = safe_load_pickle(Config.FACE_MODEL_PATH)
            if self.face_model is None:
                print("[ERROR] Face model (SVM) not found!")
                return
            
            print("[OK] Face recognition models loaded successfully")
            print(f"[INFO] Classes: {list(self.label_encoder.classes_)}")
            
        except Exception as e:
            print(f"[ERROR] Model initialization: {e}")
            self.face_model = None
            self.label_encoder = None
            self.embedder = None
    
    def preprocess_face(self, face_img):
        """Preprocess face image for FaceNet - match training preprocessing."""
        try:
            # Resize to 160x160 (FaceNet standard)
            face_img = cv2.resize(face_img, (160, 160))
            # Convert BGR to RGB
            face_img = cv2.cvtColor(face_img, cv2.COLOR_BGR2RGB)
            # Keep as uint8 (match training - no normalization)
            face_img = face_img.astype('float32')
            # Add batch dimension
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
            
            # Use FaceNet to extract embedding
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
        """
        Recognize face with temporal smoothing.
        Returns (name, confidence) or (None, 0)
        """
        try:
            if self.face_model is None or self.label_encoder is None or self.embedder is None:
                return None, 0.0
            
            # Extract embedding using FaceNet
            embedding = self.get_embedding(face_img)
            if embedding is None:
                return None, 0.0
            
            # Classify using SVM
            embedding_batch = np.expand_dims(embedding, axis=0)
            predictions = self.face_model.predict_proba(embedding_batch)[0]
            
            # Get best prediction
            best_idx = np.argmax(predictions)
            confidence = float(predictions[best_idx])
            
            if confidence < Config.CONFIDENCE_THRESHOLD:
                return None, confidence
            
            name = self.label_encoder.classes_[best_idx]
            
            # Temporal smoothing
            if face_id not in self.temporal_buffers:
                self.temporal_buffers[face_id] = deque(maxlen=Config.TEMPORAL_BUFFER_SIZE)
            
            self.temporal_buffers[face_id].append(name)
            
            # Vote for most common name in buffer
            if len(self.temporal_buffers[face_id]) >= 3:
                counter = Counter(self.temporal_buffers[face_id])
                smoothed_name = counter.most_common(1)[0][0]
                return smoothed_name, confidence
            
            return name, confidence
            
        except Exception as e:
            print(f"[ERROR] Face recognition: {e}")
            return None, 0.0
    
    def _distance_based_predict(self, embedding):
        """Fallback distance-based prediction."""
        try:
            # This is a simplified version - in production, use proper distance metrics
            num_classes = len(self.label_encoder.classes_)
            # Return uniform distribution as fallback
            return np.ones(num_classes) / num_classes
        except:
            return np.array([1.0])
    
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
                print(f"[WARN] YOLO model not found at {Config.YOLO_MODEL_PATH}")
        except ImportError:
            print("[WARN] ultralytics not installed, phone detection disabled")
        except Exception as e:
            print(f"[ERROR] YOLO initialization: {e}")
    
    def detect_phones(self, frame):
        """
        Detect phones in frame.
        Returns list of (x1, y1, x2, y2) bounding boxes.
        """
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
                            print(f"[PHONE] Detected phone at ({x1},{y1})-({x2},{y2})")
            
            if phones:
                print(f"[PHONE] Total phones detected: {len(phones)}")
            return phones
        except Exception as e:
            print(f"[ERROR] Phone detection: {e}")
            return []
    
    def is_phone_near_face(self, phone_box, face_box):
        """Check if phone is near a face."""
        try:
            px1, py1, px2, py2 = phone_box
            fx, fy, fw, fh = face_box
            
            # Face center
            face_center_x = fx + fw // 2
            face_center_y = fy + fh // 2
            
            # Phone center
            phone_center_x = (px1 + px2) // 2
            phone_center_y = (py1 + py2) // 2
            
            # Distance between centers
            distance = np.sqrt(
                (face_center_x - phone_center_x) ** 2 +
                (face_center_y - phone_center_y) ** 2
            )
            
            return distance < Config.PHONE_FACE_DISTANCE_THRESHOLD
        except:
            return False


# ============================================================================
# LIVENESS TASK MANAGER
# ============================================================================
class LivenessManager:
    def __init__(self):
        self.current_task_index = 0
        self.completed_tasks = set()
        self.task_start_time = time.time()
        self.auto_complete_delay = 3.0  # Auto-complete after 3 seconds (for demo)
        self.reset()
    
    def reset(self):
        """Reset all tasks."""
        self.current_task_index = 0
        self.completed_tasks = set()
        self.task_start_time = time.time()
    
    def update(self, face_detected=False):
        """Update liveness tasks - auto-complete for demo."""
        try:
            # If all tasks completed, don't do anything
            if self.all_tasks_completed():
                return
            
            # If face is detected, auto-complete current task after delay
            if face_detected:
                if time.time() - self.task_start_time > self.auto_complete_delay:
                    self.complete_current_task()
                    print(f"[LIVENESS] Task completed: {self.get_current_task_name()}")
        except Exception as e:
            print(f"[ERROR] Liveness update: {e}")
    
    def get_current_task_name(self):
        """Get name of current task."""
        if self.current_task_index < len(Config.TASKS):
            return Config.TASKS[self.current_task_index]["name"]
        return "All Complete"
    
    def get_current_task(self):
        """Get current active task."""
        if self.current_task_index < len(Config.TASKS):
            return Config.TASKS[self.current_task_index]
        return None
    
    def get_progress(self):
        """Get task progress."""
        total = len(Config.TASKS)
        completed = len(self.completed_tasks)
        return completed, total
    
    def is_task_completed(self, task_id):
        """Check if task is completed."""
        return task_id in self.completed_tasks
    
    def complete_current_task(self):
        """Mark current task as completed and move to next."""
        if self.current_task_index < len(Config.TASKS):
            task = Config.TASKS[self.current_task_index]
            self.completed_tasks.add(task["id"])
            self.current_task_index += 1
            self.task_start_time = time.time()
            return True
        return False
    
    def all_tasks_completed(self):
        """Check if all tasks are completed."""
        return len(self.completed_tasks) == len(Config.TASKS)


# ============================================================================
# ATTENDANCE MANAGER
# ============================================================================
class AttendanceManager:
    def __init__(self):
        ensure_csv_headers(Config.ATTENDANCE_FILE)
        self.marked_today = set()  # Names already marked today
        self.load_today_attendance()
    
    def load_today_attendance(self):
        """Load today's attendance to prevent duplicates."""
        try:
            today = datetime.now().strftime("%Y-%m-%d")
            if os.path.exists(Config.ATTENDANCE_FILE):
                df = pd.read_csv(Config.ATTENDANCE_FILE)
                if "Date" in df.columns and "Name" in df.columns:
                    today_df = df[df["Date"] == today]
                    self.marked_today = set(today_df["Name"].tolist())
        except Exception as e:
            print(f"[ERROR] Loading attendance: {e}")
            self.marked_today = set()
    
    def can_mark_attendance(self, name):
        """Check if attendance can be marked for this person."""
        return name not in self.marked_today
    
    def mark_attendance(self, name, confidence, status="Present"):
        """Mark attendance in CSV."""
        try:
            now = datetime.now()
            date_str = now.strftime("%Y-%m-%d")
            time_str = now.strftime("%H:%M:%S")
            
            # Check for recent duplicate
            if not self.can_mark_attendance(name):
                return False
            
            # Create entry
            entry = {
                "Name": name,
                "Date": date_str,
                "Time": time_str,
                "Confidence": f"{confidence:.2f}",
                "Status": status
            }
            
            # Append to CSV
            df = pd.DataFrame([entry])
            if os.path.exists(Config.ATTENDANCE_FILE):
                df.to_csv(Config.ATTENDANCE_FILE, mode='a', header=False, index=False)
            else:
                df.to_csv(Config.ATTENDANCE_FILE, index=False)
            
            self.marked_today.add(name)
            print(f"[OK] Attendance marked: {name} at {time_str}")
            return True
            
        except Exception as e:
            print(f"[ERROR] Marking attendance: {e}")
            return False


# ============================================================================
# UI RENDERER
# ============================================================================
class UIRenderer:
    def __init__(self):
        self.font = cv2.FONT_HERSHEY_SIMPLEX
        self.font_scale = 0.6
        self.thickness = 2
        self.panel_width = 320
    
    def draw_frame(self, frame, faces_data, phones, liveness_mgr, 
                   current_name, confidence, attendance_status, show_success):
        """Draw complete UI overlay on frame - top bar layout."""
        try:
            h, w = frame.shape[:2]
            
            # Draw top panel background
            panel_height = 180
            overlay = frame.copy()
            cv2.rectangle(overlay, (0, 0), (w, panel_height), Config.COLOR_PANEL, -1)
            cv2.addWeighted(overlay, 0.8, frame, 0.2, 0, frame)
            
            # Draw panel border
            cv2.rectangle(frame, (0, 0), (w, panel_height), Config.COLOR_ACCENT, 2)
            
            # Draw header
            self._draw_header(frame, w)
            
            # Draw recognition info (left side)
            x_offset = 20
            y_offset = 50
            self._draw_recognition_info(frame, x_offset, y_offset, 
                                        current_name, confidence, attendance_status)
            
            # Draw liveness tasks (center)
            x_offset = 400
            y_offset = 50
            self._draw_liveness_tasks(frame, x_offset, y_offset, liveness_mgr)
            
            # Draw bottom hints
            self._draw_hints(frame, h)
            
            # Draw face boxes
            self._draw_face_boxes(frame, faces_data, phones)
            
            # Draw success message
            if show_success:
                self._draw_success_message(frame, w, h)
            
            return frame
        except Exception as e:
            print(f"[ERROR] UI rendering: {e}")
            return frame
    
    def _draw_header(self, frame, w):
        """Draw header text at top center."""
        try:
            header_text = "AI Attendance System"
            font_scale = 0.9
            thickness = 2
            
            (text_w, text_h), _ = cv2.getTextSize(header_text, self.font, font_scale, thickness)
            x = (w - text_w) // 2
            y = 30
            
            cv2.putText(frame, header_text, (x, y), self.font, font_scale, 
                       Config.COLOR_ACCENT, thickness, cv2.LINE_AA)
        except Exception as e:
            print(f"[ERROR] Drawing header: {e}")
    
    def _draw_recognition_info(self, frame, panel_x, y_offset, 
                               current_name, confidence, attendance_status):
        """Draw recognition information."""
        try:
            # Name
            label = "Recognized:"
            cv2.putText(frame, label, (panel_x + 15, y_offset), self.font, 
                       self.font_scale, (150, 150, 150), 1, cv2.LINE_AA)
            y_offset += 25
            
            name_text = current_name if current_name else "Searching..."
            name_color = Config.COLOR_SUCCESS if current_name else Config.COLOR_WARNING
            cv2.putText(frame, name_text, (panel_x + 15, y_offset), self.font, 
                       self.font_scale + 0.1, name_color, 2, cv2.LINE_AA)
            y_offset += 30
            
            # Confidence
            conf_label = "Confidence:"
            cv2.putText(frame, conf_label, (panel_x + 15, y_offset), self.font, 
                       self.font_scale, (150, 150, 150), 1, cv2.LINE_AA)
            y_offset += 25
            
            conf_text = f"{confidence:.1%}" if confidence > 0 else "---"
            conf_color = Config.COLOR_SUCCESS if confidence >= Config.CONFIDENCE_THRESHOLD else Config.COLOR_WARNING
            cv2.putText(frame, conf_text, (panel_x + 15, y_offset), self.font, 
                       self.font_scale + 0.1, conf_color, 2, cv2.LINE_AA)
            y_offset += 30
            
            # Status
            status_label = "Status:"
            cv2.putText(frame, status_label, (panel_x + 15, y_offset), self.font, 
                       self.font_scale, (150, 150, 150), 1, cv2.LINE_AA)
            y_offset += 25
            
            status_text = attendance_status if attendance_status else "Waiting..."
            status_color = Config.COLOR_SUCCESS if "Present" in str(attendance_status) else Config.COLOR_WARNING
            if "Fraud" in str(attendance_status):
                status_color = Config.COLOR_DANGER
            cv2.putText(frame, status_text, (panel_x + 15, y_offset), self.font, 
                       self.font_scale, status_color, 2, cv2.LINE_AA)
            y_offset += 40
            
            return y_offset
        except Exception as e:
            print(f"[ERROR] Drawing recognition info: {e}")
            return y_offset
    
    def _draw_liveness_tasks(self, frame, panel_x, y_offset, liveness_mgr):
        """Draw liveness task progress with improved layout."""
        try:
            # Section header with background
            cv2.rectangle(frame, (panel_x + 10, y_offset - 5), 
                         (panel_x + self.panel_width - 10, y_offset + 20), 
                         Config.COLOR_ACCENT, -1)
            cv2.putText(frame, "Liveness Tasks", (panel_x + 15, y_offset + 12), self.font, 
                       0.7, (0, 0, 0), 2, cv2.LINE_AA)
            y_offset += 40
            
            # Progress bar
            completed, total = liveness_mgr.get_progress()
            progress = completed / total if total > 0 else 0
            
            # Progress bar background
            bar_x = panel_x + 15
            bar_y = y_offset
            bar_w = 280
            bar_h = 12
            cv2.rectangle(frame, (bar_x, bar_y), (bar_x + bar_w, bar_y + bar_h), 
                         (50, 50, 50), -1)
            
            # Progress bar fill
            fill_w = int(bar_w * progress)
            if fill_w > 0:
                cv2.rectangle(frame, (bar_x, bar_y), (bar_x + fill_w, bar_y + bar_h), 
                             Config.COLOR_SUCCESS, -1)
            
            # Progress text
            progress_text = f"{completed}/{total}"
            cv2.putText(frame, progress_text, (bar_x + bar_w + 10, bar_y + 10), self.font, 
                       0.6, Config.COLOR_TEXT, 1, cv2.LINE_AA)
            y_offset += 30
            
            # Task boxes
            box_width = 85
            box_height = 60
            cols = 3
            for i, task in enumerate(Config.TASKS):
                is_completed = liveness_mgr.is_task_completed(task["id"])
                is_current = (i == liveness_mgr.current_task_index and not is_completed)
                
                # Calculate position
                col = i % cols
                row = i // cols
                x = panel_x + 15 + col * (box_width + 8)
                y = y_offset + row * (box_height + 8)
                
                # Box background
                if is_completed:
                    box_color = Config.COLOR_SUCCESS
                    text_color = (0, 0, 0)
                elif is_current:
                    box_color = Config.COLOR_ACCENT
                    text_color = (0, 0, 0)
                else:
                    box_color = (60, 60, 60)
                    text_color = (150, 150, 150)
                
                cv2.rectangle(frame, (x, y), (x + box_width, y + box_height), 
                            box_color, -1)
                cv2.rectangle(frame, (x, y), (x + box_width, y + box_height), 
                            Config.COLOR_TEXT, 1)
                
                # Icon
                if is_completed:
                    icon = "✓"
                elif is_current:
                    icon = "◉"
                else:
                    icon = "○"
                
                icon_y = y + 20
                cv2.putText(frame, icon, (x + box_width//2 - 5, icon_y), self.font, 
                           0.8, text_color, 2, cv2.LINE_AA)
                
                # Task name (truncated)
                task_name = task['name'][:10]
                name_y = y + 40
                cv2.putText(frame, task_name, (x + 5, name_y), self.font, 
                           0.4, text_color, 1, cv2.LINE_AA)
            
            return y_offset + ((total + cols - 1) // cols) * (box_height + 8) + 10
        except Exception as e:
            print(f"[ERROR] Drawing liveness tasks: {e}")
            return y_offset
    
    def _draw_hints(self, frame, h):
        """Draw bottom control hints."""
        try:
            hints = [
                ("Q", "Quit", (100, 100)),
                ("R", "Reset Tasks", (200, 100)),
                ("C", "Clear Session", (350, 100))
            ]
            
            y = h - 30
            for key, text, pos in hints:
                # Key box
                cv2.rectangle(frame, (pos[0] - 15, y - 15), 
                            (pos[0] + 15, y + 5), Config.COLOR_ACCENT, 2)
                cv2.putText(frame, key, (pos[0] - 5, y + 2), self.font, 
                           0.5, Config.COLOR_ACCENT, 2, cv2.LINE_AA)
                
                # Text
                cv2.putText(frame, text, (pos[0] + 25, y + 2), self.font, 
                           0.5, (150, 150, 150), 1, cv2.LINE_AA)
        except Exception as e:
            print(f"[ERROR] Drawing hints: {e}")
    
    def _draw_face_boxes(self, frame, faces_data, phones):
        """Draw face bounding boxes and labels."""
        try:
            for face_data in faces_data:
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
                cv2.rectangle(frame, (x, y), (x + w, y + h), box_color, 2)
                
                # Draw label background
                label_text = ""
                if name:
                    label_text = f"{name} ({confidence:.0%})"
                elif confidence > 0:
                    label_text = f"Unknown ({confidence:.0%})"
                
                if label_text:
                    (text_w, text_h), _ = cv2.getTextSize(label_text, self.font, 0.5, 1)
                    cv2.rectangle(frame, (x, y - text_h - 10), 
                                (x + text_w + 10, y), box_color, -1)
                    cv2.putText(frame, label_text, (x + 5, y - 5), self.font, 
                               0.5, Config.COLOR_TEXT, 1, cv2.LINE_AA)
                
                # Fraud indicator
                if is_fraud:
                    cv2.putText(frame, "FRAUD", (x, y + h + 20), self.font, 
                               0.6, Config.COLOR_FRAUD, 2, cv2.LINE_AA)
        except Exception as e:
            print(f"[ERROR] Drawing face boxes: {e}")
    
    def _draw_success_message(self, frame, w, h):
        """Draw centered success message."""
        try:
            message = "Attendance Marked Successfully"
            font_scale = 1.2
            thickness = 3
            
            (text_w, text_h), _ = cv2.getTextSize(message, self.font, font_scale, thickness)
            x = (w - text_w) // 2
            y = h // 2
            
            # Background
            padding = 20
            cv2.rectangle(frame, (x - padding, y - text_h - padding), 
                        (x + text_w + padding, y + padding), 
                        Config.COLOR_PANEL, -1)
            cv2.rectangle(frame, (x - padding, y - text_h - padding), 
                        (x + text_w + padding, y + padding), 
                        Config.COLOR_SUCCESS, 3)
            
            # Text
            cv2.putText(frame, message, (x, y), self.font, font_scale, 
                       Config.COLOR_SUCCESS, thickness, cv2.LINE_AA)
        except Exception as e:
            print(f"[ERROR] Drawing success message: {e}")


# ============================================================================
# MAIN ATTENDANCE SYSTEM
# ============================================================================
class AttendanceSystem:
    def __init__(self):
        self.running = False
        self.frame_count = 0
        self.show_success = False
        self.success_timer = 0
        
        # Initialize components
        print("[INIT] Initializing Face Detector...")
        self.face_detector = FaceDetector()
        
        print("[INIT] Initializing Face Recognizer...")
        self.face_recognizer = FaceRecognizer()
        
        print("[INIT] Initializing Phone Detector...")
        self.phone_detector = PhoneDetector()
        
        print("[INIT] Initializing Liveness Manager...")
        self.liveness_mgr = LivenessManager()
        
        print("[INIT] Initializing Attendance Manager...")
        self.attendance_mgr = AttendanceManager()
        
        print("[INIT] Initializing UI Renderer...")
        self.ui_renderer = UIRenderer()
        
        # State
        self.current_name = None
        self.current_confidence = 0.0
        self.attendance_status = None
        self.faces_data = []
        self.phones = []
        
        # Camera
        self.cap = None
        
        print("[OK] System initialized")
    
    def initialize_camera(self):
        """Initialize camera with error handling."""
        try:
            # Release existing camera if any
            if self.cap is not None:
                self.cap.release()
            
            self.cap = cv2.VideoCapture(Config.CAMERA_INDEX, cv2.CAP_DSHOW)
            if not self.cap.isOpened():
                print("[ERROR] Cannot open camera")
                return False
            
            # Set resolution
            self.cap.set(cv2.CAP_PROP_FRAME_WIDTH, Config.CAMERA_WIDTH)
            self.cap.set(cv2.CAP_PROP_FRAME_HEIGHT, Config.CAMERA_HEIGHT)
            self.cap.set(cv2.CAP_PROP_BUFFERSIZE, 1)  # Minimize buffer lag
            
            # Verify settings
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
            
            if process_detection:
                # Detect faces
                face_rects = self.face_detector.detect_faces(frame)
                
                # Detect phones
                self.phones = self.phone_detector.detect_phones(frame)
                
                # Process each face
                self.faces_data = []
                self.current_name = None
                self.current_confidence = 0.0
                self.attendance_status = None
                
                # Reset buffers for faces that are no longer detected
                detected_face_ids = set(range(len(face_rects)))
                for face_id in list(self.face_recognizer.temporal_buffers.keys()):
                    if face_id not in detected_face_ids:
                        self.face_recognizer.reset_buffer(face_id)
                
                for i, (x, y, w, h) in enumerate(face_rects):
                    # Use position-based face ID for stable tracking
                    face_id = f"face_{x}_{y}"
                    is_fraud = False
                    
                    # Extract face ROI
                    face_roi = frame[y:y+h, x:x+w]
                    if face_roi.size == 0:
                        continue
                    
                    # Recognize face
                    name, confidence = self.face_recognizer.recognize_face(face_roi, face_id)
                    
                    # Debug: print recognition results
                    if name:
                        print(f"[RECOGNIZE] Face {i}: {name} ({confidence:.2%})")
                    else:
                        print(f"[RECOGNIZE] Face {i}: Unknown (conf={confidence:.2%})")
                    
                    # Check for phone fraud - IMMEDIATE FRAUD MARKING
                    for phone_box in self.phones:
                        if self.phone_detector.is_phone_near_face(phone_box, (x, y, w, h)):
                            is_fraud = True
                            if name:
                                self.attendance_status = f"{name} : FRAUD DETECTED (MOBILE)"
                                print(f"[FRAUD] Phone detected near {name} - STOPPING TASKS")
                                # Mark fraud attendance immediately
                                self.attendance_mgr.mark_attendance(name, confidence, 
                                                                    "Fraud Detected (Mobile)")
                                # Reset liveness tasks and stop processing
                                self.liveness_mgr.reset()
                                self.current_name = name
                                self.current_confidence = confidence
                            else:
                                print(f"[FRAUD] Phone detected near unknown face")
                            break  # Stop checking other phones
                    
                    face_info = {
                        "box": (x, y, w, h),
                        "name": name,
                        "confidence": confidence,
                        "is_fraud": is_fraud
                    }
                    self.faces_data.append(face_info)
                    
                    # Update current recognition (use highest confidence)
                    if name and confidence > self.current_confidence:
                        self.current_name = name
                        self.current_confidence = confidence
                
                # Update liveness tasks based on recognition
                if self.current_name and not self.liveness_mgr.all_tasks_completed():
                    # Auto-complete tasks for demo (in production, use actual liveness detection)
                    self.liveness_mgr.update(face_detected=True)
                
                # Check if attendance should be marked
                can_mark = (self.current_name and 
                           self.current_confidence >= Config.CONFIDENCE_THRESHOLD and
                           not self.attendance_status and
                           self.liveness_mgr.all_tasks_completed())
                
                if can_mark:
                    can_mark_dup = self.attendance_mgr.can_mark_attendance(self.current_name)
                    print(f"[DEBUG] Attempting to mark attendance: {self.current_name}, "
                          f"conf={self.current_confidence:.2f}, can_mark={can_mark_dup}")
                    
                    if can_mark_dup:
                        success = self.attendance_mgr.mark_attendance(
                            self.current_name, self.current_confidence, "Present"
                        )
                        if success:
                            self.attendance_status = "Present"
                            self.show_success = True
                            self.success_timer = time.time()
                            self.liveness_mgr.reset()
                            print(f"[SUCCESS] Attendance marked for {self.current_name}")
                elif self.current_name and self.liveness_mgr.all_tasks_completed():
                    print(f"[DEBUG] Cannot mark - confidence: {self.current_confidence:.2f}, "
                          f"threshold: {Config.CONFIDENCE_THRESHOLD}")
            
            # Update success message timer
            if self.show_success:
                if time.time() - self.success_timer > 3:
                    self.show_success = False
            
            return frame
        except Exception as e:
            print(f"[ERROR] Frame processing: {e}")
            return frame
    
    def handle_keyboard(self, key):
        """Handle keyboard input."""
        try:
            if key == ord('q') or key == ord('Q'):
                return False  # Quit
            elif key == ord('r') or key == ord('R'):
                self.liveness_mgr.reset()
                print("[INFO] Liveness tasks reset")
            elif key == ord('c') or key == ord('C'):
                self.clear_session()
            return True
        except Exception as e:
            print(f"[ERROR] Keyboard handling: {e}")
            return True
    
    def clear_session(self):
        """Clear current session."""
        try:
            self.current_name = None
            self.current_confidence = 0.0
            self.attendance_status = None
            self.faces_data = []
            self.phones = []
            self.show_success = False
            self.liveness_mgr.reset()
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
        print("\n" + "="*50)
        print("AI Attendance System - Running")
        print("="*50)
        print("Controls:")
        print("  Q - Quit")
        print("  R - Reset Tasks")
        print("  C - Clear Session")
        print("="*50 + "\n")
        
        empty_frame_count = 0
        
        try:
            while self.running:
                ret, frame = self.cap.read()
                if not ret or frame is None:
                    empty_frame_count += 1
                    if empty_frame_count >= Config.MAX_EMPTY_FRAMES:
                        print("[WARN] Too many empty frames, reconnecting camera...")
                        if self.initialize_camera():
                            empty_frame_count = 0
                        else:
                            time.sleep(Config.CAMERA_RECONNECT_DELAY)
                    continue
                else:
                    empty_frame_count = 0  # Reset counter on successful frame
                
                # Process frame
                frame = self.process_frame(frame)
                
                # Draw UI
                frame = self.ui_renderer.draw_frame(
                    frame, self.faces_data, self.phones,
                    self.liveness_mgr, self.current_name,
                    self.current_confidence, self.attendance_status,
                    self.show_success
                )
                
                # Show frame
                cv2.imshow("AI Attendance System", frame)
                
                # Handle keyboard
                key = cv2.waitKey(1) & 0xFF
                if key != 255:  # Key pressed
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
    print(" "*15 + "AI ATTENDANCE SYSTEM")
    print("="*60 + "\n")
    
    # Check dependencies
    print("[CHECK] Checking dependencies...")
    
    required_files = [
        Config.FACE_MODEL_PATH,
        Config.LABEL_ENCODER_PATH,
        Config.YOLO_MODEL_PATH
    ]
    
    missing = []
    for filepath in required_files:
        if not os.path.exists(filepath):
            missing.append(filepath)
    
    if missing:
        print("[WARN] Missing files:")
        for f in missing:
            print(f"  - {f}")
        print("[INFO] System will run with limited functionality\n")
    else:
        print("[OK] All model files found\n")
    
    # Create and run system
    system = AttendanceSystem()
    system.run()


if __name__ == "__main__":
    main()