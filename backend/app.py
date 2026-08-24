import cv2
import numpy as np
from flask import Flask, Response
from flask_cors import CORS
from tensorflow.keras.models import load_model
from collections import deque

app = Flask(__name__)
CORS(app)

# Load trained model
model = load_model("../model/emotion_model.h5")

emotion_labels = [
    'Angry', 'Disgust', 'Fear',
    'Happy', 'Sad', 'Surprise', 'Neutral'
]

# Face detection
face_cascade = cv2.CascadeClassifier(
    cv2.data.haarcascades + "haarcascade_frontalface_default.xml"
)

# Webcam
camera = cv2.VideoCapture(0)

# Store last 15 predictions
emotion_history = deque(maxlen=15)

def generate_frames():
    while True:
        success, frame = camera.read()
        if not success:
            break

        gray = cv2.cvtColor(frame, cv2.COLOR_BGR2GRAY)
        faces = face_cascade.detectMultiScale(gray, 1.3, 5)

        for (x, y, w, h) in faces:
            face = gray[y:y+h, x:x+w]
            face = cv2.resize(face, (48, 48))
            face = face / 255.0
            face = np.reshape(face, (1, 48, 48, 1))

            prediction = model.predict(face, verbose=0)[0]

            # 🔥 Raw prediction
            predicted_emotion = emotion_labels[np.argmax(prediction)]
            emotion_history.append(predicted_emotion)

            # 🔥 Smooth emotion (majority voting)
            emotion = max(set(emotion_history), key=emotion_history.count)

            # Confidence
            confidence = int(np.max(prediction) * 100)
            label = f"{emotion} ({confidence}%)"

            # Draw box
            cv2.rectangle(frame, (x, y), (x+w, y+h), (0, 255, 0), 2)
            cv2.putText(frame, label, (x, y-10),
                        cv2.FONT_HERSHEY_SIMPLEX, 0.8, (255, 0, 0), 2)

            # 🔥 Show probabilities
            y_offset = y + h + 20
            for i, emo in enumerate(emotion_labels):
                prob = int(prediction[i] * 100)
                text = f"{emo}: {prob}%"
                cv2.putText(frame, text, (x, y_offset),
                            cv2.FONT_HERSHEY_SIMPLEX, 0.4, (0, 255, 255), 1)
                y_offset += 15

        # 🔥 Emotion history panel
        hx, hy = 10, 30
        cv2.putText(frame, "Emotion History:", (hx, hy),
                    cv2.FONT_HERSHEY_SIMPLEX, 0.6, (255, 255, 255), 2)

        for i, emo in enumerate(reversed(emotion_history)):
            cv2.putText(frame, emo, (hx, hy + 25 + i*18),
                        cv2.FONT_HERSHEY_SIMPLEX, 0.5, (0, 200, 255), 1)

        # Encode frame
        ret, buffer = cv2.imencode('.jpg', frame)
        frame = buffer.tobytes()

        yield (b'--frame\r\n'
               b'Content-Type: image/jpeg\r\n\r\n' + frame + b'\r\n')

@app.route('/video')
def video():
    return Response(generate_frames(),
                    mimetype='multipart/x-mixed-replace; boundary=frame')

if __name__ == "__main__":
    app.run(debug=True)
    