import time
from pathlib import Path

import cv2
import numpy as np
from tensorflow.keras.models import load_model


# Load your trained CNN V2 model.
project_dir = Path(__file__).resolve().parent.parent
model_path = project_dir / "models" / "cnn_v2_best.keras"

if not model_path.exists():
    raise FileNotFoundError(f"Model not found: {model_path}")

model = load_model(model_path)

# This order matches the labels used to train your CNN V2.
emotion_labels = [
    "Angry",
    "Disgust",
    "Fear",
    "Happy",
    "Sad",
    "Surprise",
    "Neutral",
]

# Load OpenCV's built-in face detector.
face_detector = cv2.CascadeClassifier(
    cv2.data.haarcascades + "haarcascade_frontalface_default.xml"
)

if face_detector.empty():
    raise RuntimeError("Could not load the Haar Cascade face detector.")

# Start the webcam.
camera = cv2.VideoCapture(0, cv2.CAP_DSHOW)

if not camera.isOpened():
    camera.release()
    camera = cv2.VideoCapture(0)

if not camera.isOpened():
    raise RuntimeError("Could not open the webcam.")

last_debug_time = 0.0
previous_frame_time = time.perf_counter()

print("Webcam started. Press Q or Esc in the video window to quit.")

try:
    while True:
        success, frame = camera.read()

        if not success:
            print("Could not read a frame from the webcam.")
            break

        # Mirror the preview like a selfie camera.
        frame = cv2.flip(frame, 1)
        gray_frame = cv2.cvtColor(frame, cv2.COLOR_BGR2GRAY)

        faces = face_detector.detectMultiScale(
            gray_frame,
            scaleFactor=1.2,
            minNeighbors=5,
            minSize=(40, 40),
        )

        for (x, y, width, height) in faces:
            face = gray_frame[y:y + height, x:x + width]

            if face.size == 0:
                continue

            # Prepare the face in the same format used by CNN V2:
            # 48x48 grayscale pixels, normalized between 0 and 1.
            face = cv2.resize(face, (48, 48))
            face = face.astype("float32") / 255.0
            face = face.reshape(1, 48, 48, 1)

            scores = model.predict(face, verbose=0)[0]
            emotion_index = int(np.argmax(scores))
            emotion = emotion_labels[emotion_index]
            confidence = float(scores[emotion_index]) * 100

            # Print the top scores and Sad score once per second.
            now = time.perf_counter()
            if now - last_debug_time >= 1.0:
                top_indices = np.argsort(scores)[::-1][:3]
                top_scores = ", ".join(
                    f"{emotion_labels[i]} {scores[i] * 100:.1f}%"
                    for i in top_indices
                )
                print(f"Top scores: {top_scores}")
                print(f"Sad score: {scores[4] * 100:.1f}%")
                last_debug_time = now

            # Draw the face box and predicted expression.
            color = (60, 220, 100)
            label = f"{emotion} {confidence:.1f}%"

            cv2.rectangle(
                frame,
                (x, y),
                (x + width, y + height),
                color,
                2,
            )

            cv2.putText(
                frame,
                label,
                (x, max(y - 10, 25)),
                cv2.FONT_HERSHEY_SIMPLEX,
                0.65,
                color,
                2,
                cv2.LINE_AA,
            )

        if len(faces) == 0:
            cv2.putText(
                frame,
                "No face detected",
                (20, 40),
                cv2.FONT_HERSHEY_SIMPLEX,
                0.8,
                (230, 230, 230),
                2,
                cv2.LINE_AA,
            )

        # Show approximate processing speed.
        current_time = time.perf_counter()
        elapsed = current_time - previous_frame_time
        previous_frame_time = current_time
        fps = 1.0 / elapsed if elapsed > 0 else 0.0

        cv2.putText(
            frame,
            f"Faces: {len(faces)}  |  FPS: {fps:.1f}  |  Q: Quit",
            (20, frame.shape[0] - 18),
            cv2.FONT_HERSHEY_SIMPLEX,
            0.55,
            (230, 230, 230),
            1,
            cv2.LINE_AA,
        )

        cv2.imshow("Real-Time Facial Expression Recognition", frame)

        key = cv2.waitKey(1) & 0xFF
        if key == ord("q") or key == 27:
            break

finally:
    camera.release()
    cv2.destroyAllWindows()
    print("Webcam closed.")