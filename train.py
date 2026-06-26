import cv2
import os
import numpy as np

recognizer = cv2.face.LBPHFaceRecognizer_create()

dataset = "dataset"

faces = []
labels = []
label_map = {}
current_id = 0

for person in os.listdir(dataset):
    person_path = os.path.join(dataset, person)

    if not os.path.isdir(person_path):
        continue

    label_map[current_id] = person

    for img_name in os.listdir(person_path):
        img_path = os.path.join(person_path, img_name)

        img = cv2.imread(img_path, cv2.IMREAD_GRAYSCALE)
        if img is None:
            continue

        faces.append(img)
        labels.append(current_id)

    current_id += 1

faces = np.array(faces)
labels = np.array(labels)

recognizer.train(faces, labels)
recognizer.save("trainer.yml")

print("✅ Training completed")
print("Labels:", label_map)