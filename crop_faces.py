import os
import cv2
from mtcnn import MTCNN

detector = MTCNN()

input_folder = "extracted_frames"
output_folder = "dataset"

os.makedirs(output_folder, exist_ok=True)

for person in os.listdir(input_folder):

    person_path = os.path.join(input_folder, person)

    if not os.path.isdir(person_path):
        continue

    save_folder = os.path.join(output_folder, person)
    os.makedirs(save_folder, exist_ok=True)

    count = 0

    for image_name in os.listdir(person_path):

        image_path = os.path.join(person_path, image_name)

        image = cv2.imread(image_path)

        if image is None:
            continue

        rgb = cv2.cvtColor(image, cv2.COLOR_BGR2RGB)

        faces = detector.detect_faces(rgb)

        if len(faces) > 0:

            x, y, w, h = faces[0]["box"]

            x = max(0, x)
            y = max(0, y)

            face = image[y:y+h, x:x+w]

            if face.size == 0:
                continue

            face = cv2.resize(face, (160, 160))

            save_path = os.path.join(
                save_folder,
                f"face_{count}.jpg"
            )

            cv2.imwrite(save_path, face)

            count += 1

    print(f"{person}: {count} faces saved")

print("Face extraction completed!")