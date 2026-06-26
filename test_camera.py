import cv2
import time

print("Testing camera...")

# Try different backends
backends = [
    (cv2.CAP_DSHOW, "DirectShow"),
    (cv2.CAP_MSMF, "MSMF"),
    (cv2.CAP_ANY, "Any")
]

cap = None
for backend, name in backends:
    print(f"Trying {name}...")
    cap = cv2.VideoCapture(0, backend)
    if cap.isOpened():
        print(f"✓ Camera opened with {name}")
        ret, frame = cap.read()
        if ret:
            print(f"✓ Successfully read frame: {frame.shape}")
            cap.release()
            break
        else:
            print(f"✗ Cannot read frame with {name}")
            cap.release()
            cap = None
    else:
        print(f"✗ Cannot open camera with {name}")
        if cap is not None:
            cap.release()
            cap = None

if cap is None:
    print("\n[ERROR] No camera available!")
    print("Please check:")
    print("  1. Camera is connected")
    print("  2. No other app is using the camera")
    print("  3. Camera permissions are granted")
else:
    print("\n[SUCCESS] Camera is working!")
    cap.release()