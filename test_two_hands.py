import cv2
import mediapipe as mp
import numpy as np
import joblib
from collections import deque

# Load trained model
model = joblib.load("hand_sign_model_two_hands.pkl")

mp_hands = mp.solutions.hands
mp_drawing = mp.solutions.drawing_utils
hands = mp_hands.Hands(
    static_image_mode=False, max_num_hands=2, min_detection_confidence=0.5
)

# Smoothing buffer
pred_buffer = deque(maxlen=5)


def normalize_landmarks(landmarks):
    wrist = landmarks[0]
    landmarks -= wrist
    max_value = np.max(np.abs(landmarks))
    if max_value != 0:
        landmarks /= max_value
    return landmarks


cap = cv2.VideoCapture(0)

while True:
    ret, frame = cap.read()
    if not ret:
        break
    image = cv2.flip(frame, 1)
    rgb = cv2.cvtColor(image, cv2.COLOR_BGR2RGB)
    results = hands.process(rgb)

    if results.multi_hand_landmarks and results.multi_handedness:
        # Draw landmarks
        for hand_landmarks in results.multi_hand_landmarks:
            mp_drawing.draw_landmarks(image, hand_landmarks, mp_hands.HAND_CONNECTIONS)

        # Organize hands
        hands_data = {"Left": None, "Right": None}
        for hand_landmarks, handedness in zip(
            results.multi_hand_landmarks, results.multi_handedness
        ):
            label = handedness.classification[0].label
            landmarks = np.array([[lm.x, lm.y, lm.z] for lm in hand_landmarks.landmark])
            landmarks = normalize_landmarks(landmarks)
            hands_data[label] = landmarks.flatten()

        # Fill missing
        left = hands_data["Left"] if hands_data["Left"] is not None else np.zeros(63)
        right = hands_data["Right"] if hands_data["Right"] is not None else np.zeros(63)

        combined = np.concatenate([left, right])
        pred = model.predict([combined])[0]
        pred_buffer.append(pred)

        # Smooth output
        final_pred = max(set(pred_buffer), key=pred_buffer.count)
        cv2.putText(
            image,
            f"Sign: {final_pred}",
            (50, 100),
            cv2.FONT_HERSHEY_SIMPLEX,
            1.2,
            (0, 255, 0),
            3,
        )
    cv2.imshow("Both Hands Sign Recognition", image)
    if cv2.waitKey(1) & 0xFF == 27:
        break

cap.release()
cv2.destroyAllWindows()
