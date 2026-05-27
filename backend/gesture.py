import cv2
import numpy as np
import mediapipe as mp
from tensorflow.keras.models import load_model
import time

# ========================= CONFIGURATION =========================
MODEL_PATH = r"C:\projects\ASL\models\asl_detection.keras"         

LETTER_LABELS = ['A', 'B', 'Blank', 'C', 'D', 'E', 'F', 'G', 'H', 'I', 'J', 'K', 'L', 'M', 'N', 'O', 'P', 'Q', 'R', 'S', 'T', 'U', 'V', 'W', 'X', 'Y', 'Z', 'del', 'space']

# MediaPipe settings
mp_hands = mp.solutions.hands
mp_drawing = mp.solutions.drawing_utils
mp_drawing_styles = mp.solutions.drawing_styles

MIN_DETECTION_CONFIDENCE = 0.7
MIN_TRACKING_CONFIDENCE = 0.7
PREDICTION_THRESHOLD = 40   # Adjust as needed

# Crop settings
PADDING = 30        # Extra padding around hand (in pixels)
TARGET_SIZE = (224, 224)

# ================================================================

# Load model
print("Loading model...")
model = load_model(MODEL_PATH)
print(f"Model loaded! Input shape: {model.input_shape}")

# Initialize MediaPipe
hands = mp_hands.Hands(
    static_image_mode=False,
    max_num_hands=1,
    min_detection_confidence=MIN_DETECTION_CONFIDENCE,
    min_tracking_confidence=MIN_TRACKING_CONFIDENCE
)

cap = cv2.VideoCapture(0)
cap.set(cv2.CAP_PROP_FRAME_WIDTH, 640)
cap.set(cv2.CAP_PROP_FRAME_HEIGHT, 480)

print("Camera started... Press 'q' to quit.")

prev_time = time.time()
current_prediction = "Waiting..."
current_confidence = 0.0

while cap.isOpened():
    ret, frame = cap.read()
    if not ret:
        break

    frame = cv2.flip(frame, 1)   # Mirror view
    original_frame = frame.copy()
    rgb_frame = cv2.cvtColor(frame, cv2.COLOR_BGR2RGB)

    results = hands.process(rgb_frame)

    if results.multi_hand_landmarks:
        for hand_landmarks in results.multi_hand_landmarks:
            
            # Draw landmarks on original frame
            mp_drawing.draw_landmarks(
                frame,
                hand_landmarks,
                mp_hands.HAND_CONNECTIONS,
                mp_drawing_styles.get_default_hand_landmarks_style(),
                mp_drawing_styles.get_default_hand_connections_style()
            )

            # ===================== CROP HAND REGION =====================
            h, w, _ = frame.shape
            x_coords = [int(lm.x * w) for lm in hand_landmarks.landmark]
            y_coords = [int(lm.y * h) for lm in hand_landmarks.landmark]

            x_min = max(0, min(x_coords) - PADDING)
            y_min = max(0, min(y_coords) - PADDING)
            x_max = min(w, max(x_coords) + PADDING)
            y_max = min(h, max(y_coords) + PADDING)

            hand_crop = original_frame[y_min:y_max, x_min:x_max]

            if hand_crop.size == 0:
                continue

            # Resize to model input size
            hand_resized = cv2.resize(hand_crop, TARGET_SIZE)

            # Preprocess (very important)
            input_image = hand_resized.astype(np.float32) / 255.0
            input_image = np.expand_dims(input_image, axis=0)   # Shape: (1, 224, 224, 3)

            # ===================== PREDICTION =====================
            try:
                probs = model.predict(input_image, verbose=0)[0]
                class_id = np.argmax(probs)
                confidence = float(probs[class_id] * 100)

                if confidence >= PREDICTION_THRESHOLD:
                    current_prediction = LETTER_LABELS[class_id]
                    current_confidence = confidence
                else:
                    current_prediction = "Uncertain"
                    current_confidence = confidence

            except Exception as e:
                current_prediction = "Prediction Error"
                print(e)

    else:
        current_prediction = "No Hand Detected"
        current_confidence = 0.0

    # ===================== DISPLAY =====================
    current_time = time.time()
    fps = 1 / (current_time - prev_time)
    prev_time = current_time

    # Text background
    cv2.rectangle(frame, (10, 10), (520, 120), (0, 0, 0), -1)

    cv2.putText(frame, f"Prediction: {current_prediction}", (20, 50),
                cv2.FONT_HERSHEY_SIMPLEX, 1.2, (0, 255, 0), 3)
    
    cv2.putText(frame, f"Confidence: {current_confidence:.1f}%", (20, 90),
                cv2.FONT_HERSHEY_SIMPLEX, 0.9, (0, 255, 255), 2)

    cv2.putText(frame, f"FPS: {int(fps)}", (550, 30),
                cv2.FONT_HERSHEY_SIMPLEX, 0.7, (255, 255, 255), 2)

    cv2.imshow("ASL Real-Time Detection (224x224 Model)", frame)

    if cv2.waitKey(1) & 0xFF == ord('q'):
        break

cap.release()
cv2.destroyAllWindows()