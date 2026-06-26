import os
import cv2
import numpy as np
import joblib
from keras_facenet import FaceNet

print("Loading FaceNet...")
embedder = FaceNet()

print("Loading model...")
face_model = joblib.load("models/face_model.pkl")
label_encoder = joblib.load("models/label_encoder.pkl")

print("Classes in model:", label_encoder.classes_)
print()

# Test on images from each person in dataset
dataset_path = "dataset"
for person in sorted(os.listdir(dataset_path)):
    person_folder = os.path.join(dataset_path, person)
    if not os.path.isdir(person_folder):
        continue
    
    images = [f for f in os.listdir(person_folder) if f.endswith('.jpg')]
    if not images:
        continue
    
    # Test 5 random images from each person
    test_images = images[:5]
    correct = 0
    
    for img_name in test_images:
        img_path = os.path.join(person_folder, img_name)
        img = cv2.imread(img_path)
        if img is None:
            continue
        
        rgb = cv2.cvtColor(img, cv2.COLOR_BGR2RGB)
        img_resized = cv2.resize(rgb, (160, 160))
        img_expanded = np.expand_dims(img_resized, axis=0)
        
        embedding = embedder.embeddings(img_expanded)[0]
        probabilities = face_model.predict_proba([embedding])[0]
        confidence = np.max(probabilities)
        class_index = np.argmax(probabilities)
        predicted = label_encoder.inverse_transform([class_index])[0]
        
        if predicted == person:
            correct += 1
        
        print(f"{person} -> Predicted: {predicted} (conf: {confidence:.3f})")
    
    print(f"  Accuracy for {person}: {correct}/{len(test_images)}", end="\n\n")

print("=" * 60)
print("Testing ALL images and checking prediction distribution:")
print("=" * 60)

all_predictions = {c: 0 for c in label_encoder.classes_}
all_predictions["Unknown"] = 0

for person in sorted(os.listdir(dataset_path)):
    person_folder = os.path.join(dataset_path, person)
    if not os.path.isdir(person_folder):
        continue
    
    images = [f for f in os.listdir(person_folder) if f.endswith('.jpg')]
    
    for img_name in images:
        img_path = os.path.join(person_folder, img_name)
        img = cv2.imread(img_path)
        if img is None:
            continue
        
        rgb = cv2.cvtColor(img, cv2.COLOR_BGR2RGB)
        img_resized = cv2.resize(rgb, (160, 160))
        img_expanded = np.expand_dims(img_resized, axis=0)
        
        embedding = embedder.embeddings(img_expanded)[0]
        probabilities = face_model.predict_proba([embedding])[0]
        confidence = np.max(probabilities)
        class_index = np.argmax(probabilities)
        predicted = label_encoder.inverse_transform([class_index])[0]
        
        if confidence < 0.6:
            all_predictions["Unknown"] += 1
        else:
            all_predictions[predicted] += 1

print("Prediction distribution across all dataset images:")
for cls, count in all_predictions.items():
    print(f"  Predicted as {cls}: {count}")