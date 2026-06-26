import cv2
import numpy as np
from tensorflow.keras.models import load_model

# ---------------- LOAD MODEL ----------------
model = load_model("models/spoof_model.h5")

# ---------------- CAMERA ----------------
cap = cv2.VideoCapture(0)

IMG_SIZE = 128

def preprocess(face):
    face = cv2.resize(face, (IMG_SIZE, IMG_SIZE))
    face = face / 255.0
    face = np.expand_dims(face, axis=0)
    return face

while True:
    ret, frame = cap.read()
    if not ret:
        break
    

    # Flip for mirror view
    frame = cv2.flip(frame, 1)

    # We will take center region as face (simple version)
    h, w, _ = frame.shape
    x1, y1 = w//3, h//3
    x2, y2 = x1 + 200, y1 + 200

    face = frame[y1:y2, x1:x2]

    if face.size != 0:
        input_face = preprocess(face)

        prediction = model.predict(input_face)[0][0]

        # threshold
        if prediction > 0.5:
            label = "REAL"
            color = (0, 255, 0)
        else:
            label = "FAKE"
            color = (0, 0, 255)

        cv2.rectangle(frame, (x1, y1), (x2, y2), color, 2)
        cv2.putText(frame, label, (x1, y1 - 10),
                    cv2.FONT_HERSHEY_SIMPLEX, 1, color, 2)

    cv2.imshow("Anti Spoof Test", frame)

    if cv2.waitKey(1) & 0xFF == ord('q'):
        break

cap.release()
cv2.destroyAllWindows()