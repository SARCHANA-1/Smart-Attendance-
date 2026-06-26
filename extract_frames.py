import cv2
import os

video_folder = "videos"
output_folder = "extracted_frames"

os.makedirs(output_folder, exist_ok=True)

for video_file in os.listdir(video_folder):

    if video_file.endswith((".mp4", ".avi", ".mov")):

        student_name = os.path.splitext(video_file)[0]

        student_folder = os.path.join(output_folder, student_name)
        os.makedirs(student_folder, exist_ok=True)

        video_path = os.path.join(video_folder, video_file)

        cap = cv2.VideoCapture(video_path)

        frame_count = 0
        saved_count = 0

        while True:
            ret, frame = cap.read()

            if not ret:
                break

            # Save every 5th frame
            if frame_count % 5 == 0:

                frame_name = os.path.join(
                    student_folder,
                    f"frame_{saved_count}.jpg"
                )

                cv2.imwrite(frame_name, frame)
                saved_count += 1

            frame_count += 1

        cap.release()

        print(f"{student_name}: {saved_count} frames extracted")

print("All videos processed successfully!")