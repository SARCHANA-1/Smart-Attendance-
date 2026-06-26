import os
import cv2
import numpy as np
import joblib
from keras_facenet import FaceNet

# Load models
print("Loading models...")
embedder = FaceNet()
face_model = joblib.load("models/face_model.pkl")
label_encoder = joblib.load("models/label_encoder.pkl")

print(f"Classes: {label_encoder.classes_}")
print(f"Number of classes: {len(label_encoder.classes_)}")

# Test with multiple samples from different people
test_cases = [
    ("dataset/sarchu/face_0.jpg", "sarchu"),
    ("dataset/ben/face_0.jpg", "ben"),
    ("dataset/ang/face_0.jpg", "ang"),
]

for image_path, expected_name in test_cases:
    if not os.path.exists(image_path):
        print(f"\n[SKIP] {image_path} not found")
        continue
    
    print(f"\n{'='*60}")
    print(f"Testing: {image_path}")
    print(f"Expected: {expected_name}")
    
    image = cv2.imread(image_path)
    image = cv2.cvtColor(image, cv2.COLOR_BGR2RGB)
    image = cv2.resize(image, (160, 160))
    
    # Extract embedding
    face_batch = np.expand_dims(image, axis=0)
    embedding = embedder.embeddings(face_batch)[0]
    
    # Classify
    embedding_batch = np.expand_dims(embedding, axis=0)
    predictions = face_model.predict_proba(embedding_batch)[0]
    
    # Show all predictions
    print("\nAll class probabilities:")
    for class_name, prob in zip(label_encoder.classes_, predictions):
        print(f"  {class_name}: {prob:.4f} ({prob*100:.2f}%)")
    
    best_idx = np.argmax(predictions)
    confidence = predictions[best_idx]
    predicted_name = label_encoder.classes_[best_idx]
    
    print(f"\nPredicted: {predicted_name}")
    print(f"Confidence: {confidence:.4f} ({confidence*100:.2f}%)")
    print(f"Match: {'✓' if predicted_name == expected_name else '✗'}")