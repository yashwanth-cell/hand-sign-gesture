import cv2
import mediapipe as mp
import numpy as np
import csv
import os

# Initialize MediaPipe
mp_hands = mp.solutions.hands
mp_drawing = mp.solutions.drawing_utils
hands = mp_hands.Hands(
    static_image_mode=False, max_num_hands=2, min_detection_confidence=0.5
)

# Dataset file
CSV_FILE = "hand_sign_data_two_hands.csv"

# Create CSV if not exists
if not os.path.exists(CSV_FILE):
    with open(CSV_FILE, "w", newline="") as f:
        writer = csv.writer(f)
        writer.writerow(
            ["label"] + [f"{i}_{axis}" for i in range(42) for axis in ("x", "y", "z")]
        )

# Gesture key mappings
GESTURE_LABELS = {
    **{str(i): str(i) for i in range(10)},  # digits 0–9
    "o": "ok",
    "g": "go",
    "u": "up",
    "d": "down",
    "a": "start",
    "x": "exit or wrong",
    "s": "stop",
}

print("\n=== Hand Sign Data Collector (Two Hands) ===")
print("Press keys 0–9 for digits, or:")
for k, v in GESTURE_LABELS.items():
    if not k.isdigit():
        print(f"  '{k.upper()}' → {v}")
print("Tip: Hold both hands open (like '5 + 5') for STOP samples.")
print("Press 'ESC' to quit.\n")

cap = cv2.VideoCapture(0)


def normalize_landmarks(landmarks):
    """Normalize landmarks: center on wrist & scale."""
    wrist = landmarks[0]
    landmarks -= wrist
    max_value = np.max(np.abs(landmarks))
    if max_value != 0:
        landmarks /= max_value
    return landmarks


def save_sample(label, results):
    """Save one combined (Left+Right) hand sample."""
    if not (results.multi_hand_landmarks and results.multi_handedness):
        return

    hands_data = {"Left": None, "Right": None}

    for hand_landmarks, handedness in zip(
        results.multi_hand_landmarks, results.multi_handedness
    ):
        hand_label = handedness.classification[0].label
        landmarks = np.array([[lm.x, lm.y, lm.z] for lm in hand_landmarks.landmark])
        landmarks = normalize_landmarks(landmarks)
        hands_data[hand_label] = landmarks.flatten()

    left = hands_data["Left"] if hands_data["Left"] is not None else np.zeros(63)
    right = hands_data["Right"] if hands_data["Right"] is not None else np.zeros(63)
    combined = np.concatenate([left, right])

    with open(CSV_FILE, "a", newline="") as f:
        writer = csv.writer(f)
        writer.writerow([label] + combined.tolist())

    print(f"✅ Saved sample for: {label}")


while True:
    ret, frame = cap.read()
    if not ret:
        break

    image = cv2.flip(frame, 1)
    rgb = cv2.cvtColor(image, cv2.COLOR_BGR2RGB)
    results = hands.process(rgb)

    if results.multi_hand_landmarks:
        for hand_landmarks in results.multi_hand_landmarks:
            mp_drawing.draw_landmarks(image, hand_landmarks, mp_hands.HAND_CONNECTIONS)

    # Display camera feed
    cv2.imshow("Collect Both Hands", image)
    key = cv2.waitKey(1) & 0xFF

    if key == 27:  # ESC
        break

    elif chr(key).lower() in GESTURE_LABELS:
        label = GESTURE_LABELS[chr(key).lower()]
        save_sample(label, results)

cap.release()
cv2.destroyAllWindows()
