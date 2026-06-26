import os
import cv2
import numpy as np
import joblib
from keras_facenet import FaceNet

# Load models
print("Loading FaceNet embedder...")
embedder = FaceNet()

print("Loading SVM classifier...")
face_model = joblib.load("models/face_model.pkl")
label_encoder = joblib.load("models/label_encoder.pkl")

print(f"Model type: {type(face_model)}")
print(f"Label encoder classes: {label_encoder.classes_}")

# Test with a sample image
test_image_path = "dataset/12_VID-20260625-WA0006/face_0.jpg"
if os.path.exists(test_image_path):
    print(f"\nTesting with {test_image_path}...")
    image = cv2.imread(test_image_path)
    image = cv2.cvtColor(image, cv2.COLOR_BGR2RGB)
    image = cv2.resize(image, (160, 160))
    
    # Extract embedding using FaceNet
    face_batch = np.expand_dims(image, axis=0)
    embedding = embedder.embeddings(face_batch)[0]
    print(f"Embedding shape: {embedding.shape}")
    print(f"Embedding sample: {embedding[:5]}")
    
    # Classify using SVM
    embedding_batch = np.expand_dims(embedding, axis=0)
    predictions = face_model.predict_proba(embedding_batch)[0]
    best_idx = np.argmax(predictions)
    confidence = predictions[best_idx]
    name = label_encoder.classes_[best_idx]
    
    print(f"\nRecognition result:")
    print(f"  Name: {name}")
    print(f"  Confidence: {confidence:.2%}")
    print(f"  All probabilities: {list(zip(label_encoder.classes_, predictions))}")
else:
    print("Test image not found")