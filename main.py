
import cv2
from deepface import DeepFace

# Load Haar Cascade face detector
face_cascade = cv2.CascadeClassifier(
    cv2.data.haarcascades +
    "haarcascade_frontalface_default.xml"
)

# Open laptop camera
camera = cv2.VideoCapture(0)

if not camera.isOpened():
    print("Camera not found!")
    exit()

print("Starting emotion detection...")

while True:
    ret, frame = camera.read()

    if not ret:
        print("Cannot read camera!")
        break

    gray = cv2.cvtColor(frame, cv2.COLOR_BGR2GRAY)

    faces = face_cascade.detectMultiScale(
        gray, scaleFactor=1.3, minNeighbors=5
    )

    for (x, y, w, h) in faces:
        # Crop detected face
        face = frame[y:y+h, x:x+w]

        try:
            # Predict emotion using pretrained model
            result = DeepFace.analyze(
                face,
                actions=["emotion"],
                detector_backend="skip",
                enforce_detection=False,
                silent=True
            )

            emotion = result[0]["dominant_emotion"]

            # Draw rectangle and emotion label
            cv2.rectangle(
                frame, (x, y), (x+w, y+h),
                (0, 255, 0), 2
            )

            cv2.putText(
                frame, emotion.upper(),
                (x, y-10),
                cv2.FONT_HERSHEY_SIMPLEX,
                0.8, (0, 255, 0), 2
            )

        except Exception as e:
            print("Emotion prediction error:", e)

    cv2.imshow("Live Emotion Detection", frame)

    if cv2.waitKey(1) & 0xFF == ord("q"):
        break

camera.release()
cv2.destroyAllWindows()
