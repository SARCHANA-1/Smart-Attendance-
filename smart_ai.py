"""
Smart Attendance AI Module
Integrated face detection, recognition, liveness, and anti-spoofing.
Uses dlib/face_recognition (lightweight) instead of TensorFlow/FaceNet.
"""

import os
import cv2
import numpy as np
import base64
import warnings
import mediapipe as mp
from collections import deque

warnings.filterwarnings("ignore", message="Trying to unpickle estimator")

MODELS_DIR = os.path.join(os.path.dirname(os.path.abspath(__file__)), "models")

_face_model = None
_label_encoder = None
_face_data = None  # dict with "encodings" (N,128) and "labels" [str]
_yolo_model = None
_face_rec_available = False


def safe_load_pickle(path):
    try:
        import joblib
        if os.path.exists(path):
            return joblib.load(path)
    except Exception:
        pass
    try:
        import pickle
        if os.path.exists(path):
            with open(path, "rb") as f:
                return pickle.load(f)
    except Exception:
        pass
    return None


def init_models():
    global _face_model, _label_encoder, _face_data, _yolo_model, _face_rec_available

    try:
        import face_recognition
        _face_rec_available = True
    except Exception:
        _face_rec_available = False

    _face_data = safe_load_pickle(os.path.join(MODELS_DIR, "face_data.pkl"))
    _label_encoder = safe_load_pickle(os.path.join(MODELS_DIR, "label_encoder.pkl"))
    _face_model = safe_load_pickle(os.path.join(MODELS_DIR, "face_model.pkl"))

    try:
        from ultralytics import YOLO
        yolo_path = os.path.join(os.path.dirname(os.path.abspath(__file__)), "yolov8n.pt")
        if not os.path.exists(yolo_path):
            yolo_path = "yolov8n.pt"
        if os.path.exists(yolo_path):
            _yolo_model = YOLO(yolo_path)
            print(f"[AI] YOLO loaded from {yolo_path}")
    except Exception as e:
        print(f"[AI] YOLO load failed: {e}")

    enc_count = len(_face_data["encodings"]) if _face_data and "encodings" in _face_data else 0
    ready = _face_rec_available and enc_count > 0
    if ready:
        print(f"[AI] Models ready ({enc_count} encodings, {len(set(_face_data['labels'])) if _face_data else 0} classes)")
    else:
        print(f"[AI] Models ready={ready}: face_rec={_face_rec_available}, encodings={enc_count}")
    return ready


FRAUD_OBJECTS = ["cell phone", "laptop", "tv", "remote"]


class SmartAISystem:
    def __init__(self):
        self.models_ready = init_models()
        self.mp_face_mesh = mp.solutions.face_mesh
        self.face_mesh = self.mp_face_mesh.FaceMesh(
            refine_landmarks=True,
            min_detection_confidence=0.5,
            min_tracking_confidence=0.5,
        )
        self.blink_count = 0
        self.last_blink_state = False
        self.smile_detected = False
        self._liveness_check_counter = 0
        # Dynamic EAR baseline for adaptive blink detection
        self.blink_ear_buffer = deque(maxlen=30)
        self.blink_baseline_ear = 0.0
        self.blink_threshold_ratio = 0.70  # 70% of baseline = blink
        self._stored_face_center = None
        self._stored_face_size = None
        print(f"[AI] SmartAI initialized (models_ready={self.models_ready})")

    def decode_image(self, image_data):
        try:
            if "," in image_data:
                image_data = image_data.split(",")[1]
            img_bytes = base64.b64decode(image_data)
            np_arr = np.frombuffer(img_bytes, np.uint8)
            return cv2.imdecode(np_arr, cv2.IMREAD_COLOR)
        except Exception as e:
            print(f"[AI] Decode error: {e}")
            return None

    def detect_and_recognize(self, img):
        results = {"faces": [], "fraud_objects": [], "fraud_detected": False}
        if img is None:
            return results

        import face_recognition
        rgb = cv2.cvtColor(img, cv2.COLOR_BGR2RGB)
        h, w = img.shape[:2]

        face_locations = []

        # Method 1: MediaPipe face mesh (good with angles, lighting, fast)
        mp_results = self.face_mesh.process(rgb)
        if mp_results and mp_results.multi_face_landmarks:
            for landmarks in mp_results.multi_face_landmarks:
                xs = [int(lm.x * w) for lm in landmarks.landmark]
                ys = [int(lm.y * h) for lm in landmarks.landmark]
                t, b = max(0, min(ys)), min(h, max(ys))
                l, r = max(0, min(xs)), min(w, max(xs))
                pw = int((r - l) * 0.15)
                ph = int((b - t) * 0.15)
                t = max(0, t - ph)
                b = min(h, b + ph)
                l = max(0, l - pw)
                r = min(w, r + pw)
                face_locations.append((t, r, b, l))

        # Method 2: dlib HOG (fallback, good for frontal faces)
        if not face_locations:
            face_locations = face_recognition.face_locations(rgb, model="hog")

        for (top, right, bottom, left) in face_locations:
            x, y, fw, fh = left, top, right - left, bottom - top
            face_roi = img[y : y + fh, x : x + fw]

            name = None
            confidence = 0.0
            if self.models_ready and face_roi.size > 0:
                name, confidence = self._recognize(rgb, (top, right, bottom, left))
            liveness = self._quick_liveness(img, (x, y, fw, fh))
            spoof = self.check_anti_spoof(img, (x, y, fw, fh))
            fraud = self.detect_fraud_devices(img, (x, y, fw, fh))
            # If face is recognized but anti-spoof says not real → face on screen/print → fraud
            if name and spoof and not spoof.get("is_real", True):
                fraud["fraud_detected"] = True
                fraud["fraud_score"] = max(fraud["fraud_score"], 0.9)
                fraud["objects"].append({"label": "face_on_screen", "near_face": True})
                results["fraud_detected"] = True
            results["faces"].append(
                {
                    "box": {"x": x, "y": y, "width": fw, "height": fh},
                    "name": name,
                    "confidence": round(float(confidence), 4),
                    "liveness": liveness,
                    "anti_spoof": spoof,
                    "fraud": fraud,
                }
            )

        if _yolo_model:
            objects = []
            face_on_screen = []
            try:
                yolo_results = _yolo_model(img, verbose=False)
                for r in yolo_results:
                    if r.boxes is not None:
                        for box in r.boxes:
                            cls_id = int(box.cls[0])
                            cls_name = _yolo_model.names[cls_id].lower()
                            conf = float(box.conf[0])
                            if cls_name in FRAUD_OBJECTS:
                                if conf >= 0.50:
                                    objects.append(f"{cls_name}:{conf:.2f}")
                                    # Check if any face appears on this device (supplementary info)
                                    xyxy = box.xyxy[0].tolist()
                                    x1, y1, x2, y2 = map(int, xyxy)
                                    if x2 > x1 and y2 > y1 and y2 <= h and x2 <= w:
                                        device_roi = img[y1:y2, x1:x2]
                                        if device_roi.size > 0 and device_roi.shape[0] > 30 and device_roi.shape[1] > 30:
                                            device_rgb = cv2.cvtColor(device_roi, cv2.COLOR_BGR2RGB)
                                            try:
                                                dlocs = face_recognition.face_locations(device_rgb, model="hog")
                                                if dlocs:
                                                    dencs = face_recognition.face_encodings(device_rgb, dlocs)
                                                    for denc in dencs:
                                                        if _face_data and len(_face_data["encodings"]) > 0:
                                                            dd = np.linalg.norm(_face_data["encodings"] - denc, axis=1)
                                                            di = int(np.argmin(dd))
                                                            if dd[di] < 0.55:
                                                                face_on_screen.append((cls_name, _face_data["labels"][di]))
                                            except Exception:
                                                pass
                                else:
                                    print(f"[AI] YOLO low-conf {cls_name}: {conf:.3f}")
            except Exception as e:
                print(f"[AI] YOLO error: {e}")
            results["fraud_objects"] = objects
            results["face_on_screen"] = face_on_screen
            if objects:
                print(f"[AI] YOLO detected devices: {objects}")
            if face_on_screen:
                print(f"[AI] Face on screen detected: {face_on_screen}")

            # Mark fraud if ANY device detected at high confidence (≥0.50)
            if objects:
                results["fraud_detected"] = True
                for f in results["faces"]:
                    f["fraud"]["fraud_detected"] = True
                    f["fraud"]["fraud_score"] = max(f["fraud"]["fraud_score"], 0.9)
                    f["fraud"]["objects"].append({"label": "device_detected", "near_face": True})

        return results

    def _recognize(self, rgb_image, face_location):
        try:
            import face_recognition
            encodings = face_recognition.face_encodings(rgb_image, [face_location])
            if not encodings:
                return None, 0.0
            query = encodings[0]

            # Method 1: SVM (trained for between-class discrimination — primary)
            if _face_model is not None and _label_encoder is not None:
                probs = _face_model.predict_proba(np.expand_dims(query, axis=0))[0]
                best_idx = np.argmax(probs)
                conf = float(probs[best_idx])
                if conf >= 0.2:
                    label = _label_encoder.classes_[best_idx]
                    roll = label.split("_")[0]
                    return roll, conf

            # Method 2: Nearest-neighbor distance (fallback — strict threshold)
            if _face_data and len(_face_data["encodings"]) > 0:
                stored = _face_data["encodings"]
                labels = _face_data["labels"]
                dists = np.linalg.norm(stored - query, axis=1)
                best_idx = int(np.argmin(dists))
                best_dist = float(dists[best_idx])
                if best_dist < 0.45:
                    conf = max(0.0, 1.0 - (best_dist / 0.7))
                    return labels[best_idx], round(conf, 4)

            return None, 0.0
        except Exception as e:
            print(f"[AI] Recognize error: {e}")
            return None, 0.0

    def _quick_liveness(self, img, face_box):
        try:
            x, y, fw, fh = face_box
            face_roi = img[y : y + fh, x : x + fw]
            if face_roi.size == 0:
                return True
            gray = cv2.cvtColor(face_roi, cv2.COLOR_BGR2GRAY)
            lap_var = cv2.Laplacian(gray, cv2.CV_64F).var()
            if lap_var < 20:
                return False
            brightness = np.mean(gray)
            if brightness > 240 or brightness < 10:
                return False
            return True
        except Exception:
            return True

    def check_anti_spoof(self, img, face_box):
        """Multi-factor anti-spoofing: texture + depth + edge + brightness + bezel.
        Returns dict: {is_real, score, reasons}"""
        result = {"is_real": True, "score": 1.0, "reasons": []}
        try:
            x, y, fw, fh = face_box
            face_roi = img[y : y + fh, x : x + fw]
            if face_roi.size < 100:
                return result

            gray = cv2.cvtColor(face_roi, cv2.COLOR_BGR2GRAY)
            h, w = face_roi.shape[:2]
            rgb = cv2.cvtColor(face_roi, cv2.COLOR_BGR2RGB)
            scores = []

            # 1. Texture analysis (Laplacian) — printed photos have low texture
            lap_var = cv2.Laplacian(gray, cv2.CV_64F).var()
            texture_score = min(lap_var / 60.0, 1.0)
            scores.append(texture_score)
            if lap_var < 20:
                result["reasons"].append("very low texture (print)")

            # 2. 3D depth from face mesh — flat screens/prints have minimal z variation
            mesh_results = self.face_mesh.process(rgb)
            if mesh_results and mesh_results.multi_face_landmarks:
                lm = mesh_results.multi_face_landmarks[0].landmark
                z_vals = [pt.z for pt in lm]
                z_range = max(z_vals) - min(z_vals)
                depth_score = min(abs(z_range) * 15.0, 1.0)  # more sensitive
                scores.append(depth_score)
                if abs(z_range) < 0.03:
                    result["reasons"].append("flat face (screen/print)")
            else:
                scores.append(0.1)
                result["reasons"].append("no face mesh")

            # 3. Edge analysis — screens have excessive edges, prints too few
            edges = cv2.Canny(gray, 50, 150)
            edge_ratio = np.count_nonzero(edges) / max(edges.size, 1)
            edge_score = 1.0
            if edge_ratio > 0.25:
                edge_score = 0.1
                result["reasons"].append("excessive edges (screen)")
            elif edge_ratio < 0.02:
                edge_score = 0.1
                result["reasons"].append("too few edges (blurred print)")
            else:
                edge_score = max(0.3, 1.0 - edge_ratio * 1.5)
            scores.append(edge_score)

            # 4. Brightness — screens are often very bright or very dark
            brightness = np.mean(gray)
            if 30 < brightness < 230:
                scores.append(0.9)
            else:
                scores.append(0.2)
                result["reasons"].append("abnormal brightness")

            # 5. Color variance — real skin has natural color variation
            if h > 10 and w > 10:
                hsv = cv2.cvtColor(face_roi, cv2.COLOR_BGR2HSV)
                sat_std = np.std(hsv[:, :, 1])
                sat_score = min(sat_std / 40.0, 1.0)
                scores.append(sat_score)
                if sat_std < 15:
                    result["reasons"].append("low color variation")

            # 6. Screen bezel detection — look for strong horizontal/vertical lines
            expand = max(fw, fh) // 2  # expand by 50%
            x1_r = max(0, x - expand)
            y1_r = max(0, y - expand)
            x2_r = min(img.shape[1], x + fw + expand)
            y2_r = min(img.shape[0], y + fh + expand)
            region = img[y1_r:y2_r, x1_r:x2_r]
            if region.size > 0 and region.shape[0] > 30 and region.shape[1] > 30:
                rgray = cv2.cvtColor(region, cv2.COLOR_BGR2GRAY)
                edges2 = cv2.Canny(rgray, 30, 100)
                lines = cv2.HoughLinesP(edges2, 1, np.pi/180, threshold=50,
                                        minLineLength=max(50, min(region.shape)//2), maxLineGap=15)
                if lines is not None and len(lines) >= 6:
                    h_lines = 0
                    v_lines = 0
                    for line in lines:
                        x1_, y1_, x2_, y2_ = line[0]
                        angle = abs(np.degrees(np.arctan2(y2_-y1_, x2_-x1_)))
                        if angle < 10 or angle > 170:
                            h_lines += 1
                        elif 80 < angle < 100:
                            v_lines += 1
                    if h_lines >= 3 and v_lines >= 3:
                        scores.append(0.1)
                        result["reasons"].append("screen bezel detected")

            # 7. Edge sharpness — screens have unnaturally sharp cutoffs
            if fw > 20 and fh > 20:
                lap = cv2.Laplacian(gray, cv2.CV_64F)
                lap_std = np.std(lap)
                if lap_std > 200:
                    scores.append(0.1)
                    result["reasons"].append("sharp edges (screen)")
                elif lap_std < 5:
                    scores.append(0.1)
                    result["reasons"].append("blurry (print)")

            avg = float(np.mean(scores)) if scores else 0.5
            result["score"] = round(avg, 3)
            result["is_real"] = avg >= 0.6

        except Exception as e:
            print(f"[AI] anti-spoof error: {e}")
        return result

    def check_liveness_task(self, img, task_name, roll_no=None):
        if img is None:
            return {"passed": False, "details": "No image"}
        h, w = img.shape[:2]
        rgb = cv2.cvtColor(img, cv2.COLOR_BGR2RGB)
        results = self.face_mesh.process(rgb)
        if not results.multi_face_landmarks:
            return {"passed": False, "details": "No face landmarks"}
        # Multiple faces detected — other person entered frame
        if len(results.multi_face_landmarks) > 1:
            return {"passed": False, "details": "Other face detected", "extra_face": True}
        landmarks = results.multi_face_landmarks[0].landmark

        if task_name == "blink_once":
            passed = self._detect_blink(landmarks, w, h, required=1)
            result = {"passed": passed, "details": f"Blink {self.blink_count}/1"}
        elif task_name == "blink_twice":
            passed = self._detect_blink(landmarks, w, h, required=2)
            result = {"passed": passed, "details": f"Blink {self.blink_count}/2"}
        elif task_name == "look_left":
            d = self._detect_head_turn(landmarks, w, h)
            passed = d == "left"
            result = {"passed": passed, "details": f"Turn: {d}"}
        elif task_name == "look_right":
            d = self._detect_head_turn(landmarks, w, h)
            passed = d == "right"
            result = {"passed": passed, "details": f"Turn: {d}"}
        elif task_name == "look_up":
            d = self._detect_head_vertical(landmarks, w, h)
            passed = d == "up"
            result = {"passed": passed, "details": f"Head: {d}"}
        elif task_name == "look_down":
            d = self._detect_head_vertical(landmarks, w, h)
            passed = d == "down"
            result = {"passed": passed, "details": f"Head: {d}"}
        else:
            return {"passed": False, "details": "Unknown task"}

        # YOLO re-check during liveness (every ~5th frame)
        self._liveness_yolo_counter = getattr(self, '_liveness_yolo_counter', 0) + 1
        if self._liveness_yolo_counter % 5 == 0 and _yolo_model:
            try:
                yr = _yolo_model(img, verbose=False)
                yolo_devices = []
                for r in yr:
                    if r.boxes is not None:
                        for box in r.boxes:
                            cid = int(box.cls[0])
                            cn = _yolo_model.names[cid].lower()
                            cf = float(box.conf[0])
                            if cn in FRAUD_OBJECTS:
                                if cf >= 0.50:
                                    yolo_devices.append(f"{cn}:{cf:.2f}")
                                else:
                                    print(f"[AI] YOLO liveness low-conf {cn}: {cf:.3f}")
                if yolo_devices:
                    result["fraud_detected"] = True
                    result["fraud_objects"] = yolo_devices
                    result["details"] += f" device: {', '.join(yolo_devices)}"
                    print(f"[AI] Liveness device detected: {yolo_devices}")
            except Exception as e:
                print(f"[AI] liveness YOLO error: {e}")

        # Anti-spoof re-check during liveness (every ~6th frame)
        self._liveness_antispoof_counter = getattr(self, '_liveness_antispoof_counter', 0) + 1
        if self._liveness_antispoof_counter % 6 == 0:
            try:
                xs = [int(lm.x * w) for lm in landmarks]
                ys = [int(lm.y * h) for lm in landmarks]
                t, b = max(0, min(ys)), min(h, max(ys))
                l, r = max(0, min(xs)), min(w, max(xs))
                face_box = (l, t, r - l, b - t)
                spoof = self.check_anti_spoof(img, face_box)
                if not spoof.get("is_real", True):
                    result["fraud_detected"] = True
                    reasons = ", ".join(spoof.get("reasons", []))
                    result["details"] += f" anti-spoof: {reasons}"
                    print(f"[AI] Liveness anti-spoof failed: {reasons}")
            except Exception as e:
                print(f"[AI] liveness anti-spoof error: {e}")

        # Quick identity check via face position consistency (fast, no re-encoding)
        # Skip identity check during look tasks — head naturally shifts
        if task_name not in ("look_left", "look_right", "look_up", "look_down"):
            self._liveness_check_counter += 1
            if roll_no and self._liveness_check_counter == 1:
                # Store initial face bbox from landmarks
                xs = [lm.x for lm in landmarks.landmark]
                ys = [lm.y for lm in landmarks.landmark]
                self._stored_face_center = (np.mean(xs), np.mean(ys))
                self._stored_face_size = (max(xs) - min(xs)) * (max(ys) - min(ys))
            elif roll_no and self._liveness_check_counter % 10 == 0:
                # Check face hasn't moved significantly
                xs = [lm.x for lm in landmarks.landmark]
                ys = [lm.y for lm in landmarks.landmark]
                cx, cy = np.mean(xs), np.mean(ys)
                size = (max(xs) - min(xs)) * (max(ys) - min(ys))
                dx = abs(cx - self._stored_face_center[0])
                dy = abs(cy - self._stored_face_center[1])
                size_ratio = size / max(self._stored_face_size, 1e-6)
                if dx > 0.15 or dy > 0.15 or size_ratio < 0.5 or size_ratio > 1.8:
                    result["identity_mismatch"] = True
                    result["details"] += " (face position changed)"
        return result

    def detect_fraud_devices(self, img, face_box=None):
        """Detect phones, screens, and printed images using only OpenCV.
        Returns dict with detected objects and overall fraud score."""
        result = {"objects": [], "printed_photo": False, "fraud_score": 0.0, "fraud_detected": False}
        if img is None:
            return result
        h, w = img.shape[:2]
        gray = cv2.cvtColor(img, cv2.COLOR_BGR2GRAY)

        # ── 1. Contour-based device detection ──
        blurred = cv2.bilateralFilter(gray, 9, 50, 50)
        edges = cv2.Canny(blurred, 30, 100)
        kernel = cv2.getStructuringElement(cv2.MORPH_RECT, (3, 3))
        edges = cv2.dilate(edges, kernel, iterations=1)
        contours, _ = cv2.findContours(edges, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)

        img_area = h * w
        for cnt in contours:
            peri = cv2.arcLength(cnt, True)
            approx = cv2.approxPolyDP(cnt, 0.02 * peri, True)
            if len(approx) != 4:
                continue
            area = cv2.contourArea(cnt)
            if area < img_area * 0.02 or area > img_area * 0.5:
                continue
            xr, yr, wr, hr = cv2.boundingRect(cnt)
            if wr < 20 or hr < 20:
                continue
            aspect = min(wr, hr) / max(wr, hr)
            if aspect < 0.3 or aspect > 0.9:
                continue

            # Check proximity to face
            near_face = False
            if face_box:
                fx, fy, fw, fh = face_box
                cx = xr + wr // 2
                cy = yr + hr // 2
                # Is the object overlapping or near the face?
                overlap_x = max(0, min(xr + wr, fx + fw) - max(xr, fx))
                overlap_y = max(0, min(yr + hr, fy + fh) - max(yr, fy))
                if overlap_x > 0 and overlap_y > 0:
                    near_face = True
                # Or within 150px of face bounding box
                face_cx, face_cy = fx + fw // 2, fy + fh // 2
                dist = np.sqrt((cx - face_cx) ** 2 + (cy - face_cy) ** 2)
                if dist < max(fw, fh) * 1.2:
                    near_face = True

            label = "phone" if 0.4 <= aspect <= 0.65 else "screen"
            # Only flag objects near the face to avoid false positives from background
            if near_face:
                result["objects"].append({"label": label, "box": (xr, yr, wr, hr), "near_face": near_face})

        # ── 2. Printed photo / screen display detection via face ROI analysis ──
        if face_box:
            fx, fy, fw, fh = face_box
            if fw > 20 and fh > 20:
                face_roi_gray = gray[fy:fy+fh, fx:fx+fw]
                if face_roi_gray.size > 0:
                    # Edge density - screens/prints have different patterns
                    roi_edges = cv2.Canny(face_roi_gray, 30, 100)
                    edge_ratio = np.count_nonzero(roi_edges) / max(roi_edges.size, 1)

                    # Texture analysis - paper has uniform fine grain
                    laplacian_var = np.var(cv2.Laplacian(face_roi_gray, cv2.CV_64F))

                    # Color saturation variance - photos have muted colors
                    face_roi_color = img[fy:fy+fh, fx:fx+fw]
                    hsv_roi = cv2.cvtColor(face_roi_color, cv2.COLOR_BGR2HSV)
                    sat_mean = np.mean(hsv_roi[:, :, 1])
                    sat_std = np.std(hsv_roi[:, :, 1])

                    # Check for paper-like border around face
                    border_pixels = 0
                    border_check = 0
                    for bx, by in [(max(0, fx-5), fy), (fx, max(0, fy-5)),
                                   (min(w-1, fx+fw+5), fy), (fx, min(h-1, fy+fh+5))]:
                        if bx < w and by < h:
                            border_pixels += int(img[by, bx].mean())
                            border_check += 1
                    avg_border = border_pixels / max(border_check, 1)

                    # Heuristic: printed photos often have high edge ratio + low sat variance + high border brightness
                    if edge_ratio > 0.15 and sat_std < 25 and avg_border > 200:
                        result["printed_photo"] = True
                        result["objects"].append({"label": "printed_image", "near_face": True})

        # ── 3. Combined fraud score ──
        score = 0.0
        for obj in result["objects"]:
            if obj["label"] in ("phone", "screen"):
                score = max(score, 0.85 if obj.get("near_face") else 0.65)
            elif obj["label"] == "printed_image":
                score = max(score, 0.9)
        if result["printed_photo"]:
            score = max(score, 0.9)
        result["fraud_score"] = score
        result["fraud_detected"] = score > 0.5
        return result

    def _get_lm(self, lm, idx, w, h):
        return int(lm[idx].x * w), int(lm[idx].y * h)

    def _dist(self, a, b):
        return np.sqrt((a[0] - b[0]) ** 2 + (a[1] - b[1]) ** 2)

    def _detect_blink(self, lm, w, h, required=2):
        lt = self._get_lm(lm, 159, w, h)
        lb = self._get_lm(lm, 145, w, h)
        ll = self._get_lm(lm, 33, w, h)
        lr = self._get_lm(lm, 133, w, h)
        rt = self._get_lm(lm, 386, w, h)
        rb = self._get_lm(lm, 374, w, h)
        rl = self._get_lm(lm, 362, w, h)
        rr = self._get_lm(lm, 263, w, h)
        le = self._dist(lt, lb) / (self._dist(ll, lr) + 1e-6)
        re = self._dist(rt, rb) / (self._dist(rl, rr) + 1e-6)
        ear = (le + re) / 2
        # Update running baseline — track maximum EAR as open-eye baseline
        self.blink_ear_buffer.append(ear)
        self.blink_baseline_ear = max(self.blink_ear_buffer)
        # Dynamic threshold: 70% of baseline EAR = eye closed
        threshold = self.blink_baseline_ear * self.blink_threshold_ratio
        eyes_closed = ear < threshold
        if eyes_closed and not self.last_blink_state:
            self.blink_count += 1
        self.last_blink_state = eyes_closed
        return self.blink_count >= required

    def _detect_smile(self, lm, w, h):
        left = self._get_lm(lm, 61, w, h)
        right = self._get_lm(lm, 291, w, h)
        top = self._get_lm(lm, 13, w, h)
        bottom = self._get_lm(lm, 14, w, h)
        mar = self._dist(top, bottom) / (self._dist(left, right) + 1e-6)
        self.smile_detected = mar > 0.12
        return self.smile_detected

    def _detect_head_turn(self, lm, w, h):
        nose = self._get_lm(lm, 1, w, h)
        lc = self._get_lm(lm, 234, w, h)
        rc = self._get_lm(lm, 454, w, h)
        cx = (lc[0] + rc[0]) / 2
        fw = abs(rc[0] - lc[0])
        dev = (nose[0] - cx) / (fw + 1e-6)
        if dev < -0.01:
            return "left"
        elif dev > 0.01:
            return "right"
        return "center"

    def _detect_head_vertical(self, lm, w, h):
        nose = self._get_lm(lm, 1, w, h)
        chin = self._get_lm(lm, 152, w, h)
        ley = self._get_lm(lm, 33, w, h)[1]
        rey = self._get_lm(lm, 263, w, h)[1]
        eye_y = (ley + rey) / 2
        # Ratio of nose-to-eye vs nose-to-chin
        # Looking up: nose moves toward eyes → ratio decreases
        # Looking down: nose moves away from eyes → ratio increases
        nr = (nose[1] - eye_y) / (chin[1] - nose[1] + 1e-6)
        if nr < 0.35:
            return "up"
        elif nr > 0.55:
            return "down"
        return "center"

    def reset_liveness(self):
        self.blink_count = 0
        self.last_blink_state = False
        self.smile_detected = False
        self._liveness_check_counter = 0
        self.blink_ear_buffer.clear()
        self.blink_baseline_ear = 0.0
        self._stored_face_center = None
        self._stored_face_size = None
        self._liveness_yolo_counter = 0
        self._liveness_antispoof_counter = 0


def quick_add_student(video_path, roll_no):
    """Extract face encodings from one new student's video and append to models immediately.
    This lets the student be recognized for attendance right after registration,
    without waiting for the full background retrain."""
    global _face_model, _label_encoder, _face_data
    try:
        import face_recognition
        from sklearn.svm import SVC
        from sklearn.preprocessing import LabelEncoder
        import joblib

        cap = cv2.VideoCapture(video_path)
        total = int(cap.get(cv2.CAP_PROP_FRAME_COUNT))
        step = max(1, total // 15)
        idx = 0
        count = 0
        new_X, new_y = [], []
        while True:
            ret, frame = cap.read()
            if not ret or count >= 15:
                break
            if idx % step == 0:
                gray = cv2.cvtColor(frame, cv2.COLOR_BGR2GRAY)
                laplacian_var = np.var(cv2.Laplacian(gray, cv2.CV_64F))
                mean_brightness = np.mean(gray)
                if laplacian_var < 20 or mean_brightness < 30:
                    idx += 1
                    continue
                rgb = cv2.cvtColor(frame, cv2.COLOR_BGR2RGB)
                locs = face_recognition.face_locations(rgb, model="hog")
                if locs:
                    encs = face_recognition.face_encodings(rgb, locs)
                    if encs:
                        new_X.append(encs[0])
                        new_y.append(roll_no)
                        count += 1
            idx += 1
        cap.release()
        print(f"[AI] quick_add {roll_no}: {count} samples")

        if count < 2:
            print(f"[AI] quick_add {roll_no}: only {count} samples, skipping")
            return

        new_X = np.array(new_X)

        # Load existing encodings and append new ones
        old_path = os.path.join(MODELS_DIR, "face_data.pkl")
        if os.path.exists(old_path):
            old = joblib.load(old_path)
            old["encodings"] = np.vstack([old["encodings"], new_X]) if len(old["encodings"]) else new_X
            old["labels"] = list(old["labels"]) + new_y
        else:
            old = {"encodings": new_X, "labels": new_y}
        _face_data = old
        joblib.dump(_face_data, os.path.join(MODELS_DIR, "face_data.pkl"))

        # Retrain SVM with all data (fast for small datasets)
        le = LabelEncoder()
        y_enc = le.fit_transform(_face_data["labels"])
        model = SVC(kernel="linear", probability=True, gamma="scale")
        model.fit(_face_data["encodings"], y_enc)
        joblib.dump(model, os.path.join(MODELS_DIR, "face_model.pkl"))
        joblib.dump(le, os.path.join(MODELS_DIR, "label_encoder.pkl"))
        _face_model = model
        _label_encoder = le

        uniq = len(np.unique(_face_data["labels"]))
        print(f"[AI] quick_add {roll_no}: saved ({_face_data['encodings'].shape[1]}d, {uniq} classes, {len(_face_data['encodings'])} total samples)")
    except Exception as e:
        print(f"[AI] quick_add error for {roll_no}: {e}")


def retrain_model(video_dir=None):
    """Retrain face models from videos.
    Builds face_data.pkl (distance matching) + SVM fallback.
    Filters out orphaned videos (roll not in DB). Returns True on success."""
    global _face_model, _label_encoder, _face_data
    try:
        import face_recognition
        from sklearn.svm import SVC
        from sklearn.preprocessing import LabelEncoder
        import joblib
        import sqlite3

        if video_dir is None:
            video_dir = os.path.join(os.path.dirname(os.path.abspath(__file__)), "videos")
        if not os.path.isdir(video_dir):
            print(f"[AI] retrain: video_dir not found {video_dir}")
            return False

        # Query DB to know valid student roll numbers
        db_path = os.path.join(os.path.dirname(os.path.abspath(__file__)), "attendance.db")
        valid_rolls = set()
        if os.path.exists(db_path):
            try:
                conn = sqlite3.connect(db_path)
                rows = conn.execute("SELECT roll_no FROM students").fetchall()
                valid_rolls = set(str(r[0]) for r in rows)
                conn.close()
            except Exception as e:
                print(f"[AI] retrain: DB query error: {e}")

        videos = [f for f in os.listdir(video_dir) if f.endswith(".mp4")]
        if not videos:
            print("[AI] retrain: no mp4 files found")
            return False

        X, y = [], []
        for vname in videos:
            vpath = os.path.join(video_dir, vname)
            roll = os.path.splitext(vname)[0].split("_")[0]

            if valid_rolls and roll not in valid_rolls:
                print(f"[AI] retrain: skipping {vname} (roll {roll} not in DB)")
                continue

            cap = cv2.VideoCapture(vpath)
            total = int(cap.get(cv2.CAP_PROP_FRAME_COUNT))
            step = max(1, total // 30)
            idx = 0
            count = 0
            while True:
                ret, frame = cap.read()
                if not ret or count >= 30:
                    break
                if idx % step == 0:
                    # Quality filter: skip blurry or very dark frames
                    gray = cv2.cvtColor(frame, cv2.COLOR_BGR2GRAY)
                    laplacian_var = np.var(cv2.Laplacian(gray, cv2.CV_64F))
                    mean_brightness = np.mean(gray)
                    if laplacian_var < 20 or mean_brightness < 30:
                        idx += 1
                        continue
                    rgb = cv2.cvtColor(frame, cv2.COLOR_BGR2RGB)
                    locs = face_recognition.face_locations(rgb, model="hog")
                    if locs:
                        encs = face_recognition.face_encodings(rgb, locs)
                        if encs:
                            X.append(encs[0])
                            y.append(roll)
                            count += 1
                idx += 1
            cap.release()
            print(f"[AI] retrain: {vname} -> {count} samples")

        if len(X) < 2:
            print(f"[AI] retrain: only {len(X)} samples, need >=2")
            return False

        X = np.array(X)
        os.makedirs(MODELS_DIR, exist_ok=True)

        # Save face_data.pkl for distance-based matching
        _face_data = {"encodings": X, "labels": y}
        joblib.dump(_face_data, os.path.join(MODELS_DIR, "face_data.pkl"))

        # Train SVM as fallback
        le = LabelEncoder()
        y_enc = le.fit_transform(y)
        model = SVC(kernel="linear", probability=True, gamma="scale")
        model.fit(X, y_enc)
        joblib.dump(model, os.path.join(MODELS_DIR, "face_model.pkl"))
        joblib.dump(le, os.path.join(MODELS_DIR, "label_encoder.pkl"))
        _face_model = model
        _label_encoder = le

        uniq = len(np.unique(y))
        print(f"[AI] retrain: saved ({X.shape[1]}d, {uniq} classes, {len(X)} samples)")
        return True
    except Exception as e:
        print(f"[AI] retrain error: {e}")
        return False
