import os, sys, cv2, warnings, numpy as np
warnings.filterwarnings("ignore")

VIDEO_DIR = os.path.join(os.path.dirname(__file__), "videos")
MODELS_DIR = os.path.join(os.path.dirname(__file__), "models")

def extract_encodings(video_path, face_recognition, max_frames=15):
    cap = cv2.VideoCapture(video_path)
    total = int(cap.get(cv2.CAP_PROP_FRAME_COUNT))
    step = max(1, total // max_frames)
    encodings = []
    idx = 0
    while True:
        ret, frame = cap.read()
        if not ret:
            break
        if idx % step == 0:
            rgb = cv2.cvtColor(frame, cv2.COLOR_BGR2RGB)
            locs = face_recognition.face_locations(rgb, model="hog")
            if locs:
                encs = face_recognition.face_encodings(rgb, locs)
                if encs:
                    encodings.append(encs[0])
        idx += 1
    cap.release()
    return encodings

def main():
    try:
        import face_recognition
    except ImportError:
        print("face_recognition not installed"); sys.exit(1)
    try:
        from sklearn.svm import SVC
    except ImportError:
        print("scikit-learn not installed"); sys.exit(1)

    if not os.path.isdir(VIDEO_DIR):
        print(f"Video dir not found: {VIDEO_DIR}"); sys.exit(1)

    videos = [f for f in os.listdir(VIDEO_DIR) if f.endswith(".mp4")]
    if not videos:
        print("No MP4 videos found in videos/"); sys.exit(1)

    X, y = [], []
    for vname in videos:
        vpath = os.path.join(VIDEO_DIR, vname)
        label = os.path.splitext(vname)[0]
        encs = extract_encodings(vpath, face_recognition, max_frames=15)
        if encs:
            X.extend(encs)
            y.extend([label] * len(encs))
            print(f"  {vname}: {len(encs)} faces")
        else:
            print(f"  {vname}: no faces found")

    if len(X) < 2:
        print("Need at least 2 face samples to train"); sys.exit(1)

    X = np.array(X)
    from sklearn.preprocessing import LabelEncoder
    le = LabelEncoder()
    y_enc = le.fit_transform(y)

    print(f"\nTraining SVM on {len(X)} samples, {len(le.classes_)} classes")
    model = SVC(kernel="linear", probability=True, gamma="scale")
    model.fit(X, y_enc)

    os.makedirs(MODELS_DIR, exist_ok=True)
    import joblib
    joblib.dump(model, os.path.join(MODELS_DIR, "face_model.pkl"))
    joblib.dump(le, os.path.join(MODELS_DIR, "label_encoder.pkl"))
    print(f"Saved model ({X.shape[1]} dims, {len(le.classes_)} classes)")

if __name__ == "__main__":
    main()
