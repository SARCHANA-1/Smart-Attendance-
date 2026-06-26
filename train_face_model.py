import os
import cv2
import numpy as np
import joblib

from keras_facenet import FaceNet
from sklearn.preprocessing import LabelEncoder
from sklearn.svm import SVC

embedder = FaceNet()

dataset_path = "dataset"

X = []
y = []

for person in os.listdir(dataset_path):

    person_folder = os.path.join(dataset_path, person)

    if not os.path.isdir(person_folder):
        continue

    print("Processing", person)

    for image_name in os.listdir(person_folder):

        image_path = os.path.join(person_folder, image_name)

        image = cv2.imread(image_path)

        if image is None:
            continue

        image = cv2.cvtColor(image, cv2.COLOR_BGR2RGB)
        image = cv2.resize(image, (160, 160))

        face = np.expand_dims(image, axis=0)

        try:
            embedding = embedder.embeddings(face)[0]

            X.append(embedding)
            y.append(person)

        except:
            continue

print("Total samples:", len(X))

X = np.asarray(X)
y = np.asarray(y)

encoder = LabelEncoder()
y_encoded = encoder.fit_transform(y)

model = SVC(kernel='linear', probability=True)
model.fit(X, y_encoded)

os.makedirs("models", exist_ok=True)

joblib.dump(model, "models/face_model.pkl")
joblib.dump(encoder, "models/label_encoder.pkl")

print("Face model saved successfully!")