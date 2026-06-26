import cv2
from anti_spoof import check_real_face

cap = cv2.VideoCapture(0)

ret, frame = cap.read()

if ret:
    if check_real_face(frame):
        print("REAL")
    else:
        print("FAKE")

cap.release()