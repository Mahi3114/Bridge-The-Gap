import os
os.environ["TF_CPP_MIN_LOG_LEVEL"] = "3"

import cv2
import mediapipe as mp
import numpy as np
import tensorflow as tf
import time

MODEL_PATH = "model/gesture_model.h5"
LABELS_PATH = "model/labels.npy"
WINDOW = "Live Prediction (click QUIT)"
SEQ_LEN = 30
CONF_THRESH = 0.80
SMOOTH_N = 5  # simple vote over last N predictions

# Load model/labels
model = tf.keras.models.load_model(MODEL_PATH)
labels = np.load(LABELS_PATH)

mp_hands = mp.solutions.hands
mp_draw = mp.solutions.drawing_utils
hands = mp_hands.Hands(max_num_hands=2, min_detection_confidence=0.7, min_tracking_confidence=0.7)

cap = cv2.VideoCapture(0)
cv2.namedWindow(WINDOW)

# Button
btn_quit = (10, 0, 140, 0)  # will reposition
def draw_button(img, rect, text, fill=(40,40,40)):
    x1,y1,x2,y2 = rect
    cv2.rectangle(img, (x1,y1), (x2,y2), fill, -1, cv2.LINE_AA)
    cv2.rectangle(img, (x1,y1), (x2,y2), (30,30,30), 2, cv2.LINE_AA)
    (tw,th), _ = cv2.getTextSize(text, cv2.FONT_HERSHEY_SIMPLEX, 0.7, 2)
    cx = x1 + (x2-x1 - tw)//2
    cy = y1 + (y2-y1 + th)//2
    cv2.putText(img, text, (cx, cy), cv2.FONT_HERSHEY_SIMPLEX, 0.7, (255,255,255), 2, cv2.LINE_AA)

running = True
def on_mouse(event, x, y, flags, param):
    global running
    if event == cv2.EVENT_LBUTTONDOWN:
        x1,y1,x2,y2 = btn_quit
        if x1 <= x <= x2 and y1 <= y <= y2:
            running = False
cv2.setMouseCallback(WINDOW, on_mouse)

sequence = []
recent = []
sentence = []
last_word_time = 0

while running:
    ok, frame = cap.read()
    if not ok:
        break
    frame = cv2.flip(frame, 1)
    h,w = frame.shape[:2]
    # position quit button
    pad, btn_h, btn_w = 10, 40, 130
    y1 = h - btn_h - pad
    btn_quit = (pad, y1, pad + btn_w, y1 + btn_h)

    # Mediapipe
    rgb = cv2.cvtColor(frame, cv2.COLOR_BGR2RGB)
    res = hands.process(rgb)

    vec = []
    if res.multi_hand_landmarks:
        for lm in res.multi_hand_landmarks[:2]:
            mp_draw.draw_landmarks(frame, lm, mp_hands.HAND_CONNECTIONS)
            vec.extend([v for p in lm.landmark for v in (p.x, p.y, p.z)])
    if len(vec) == 63: vec.extend([0.0]*63)
    if len(vec) == 0:  vec.extend([0.0]*126)

    sequence.append(vec)
    if len(sequence) > SEQ_LEN:
        sequence.pop(0)

    word = ""
    conf = 0.0
    if len(sequence) == SEQ_LEN:
        inp = np.expand_dims(np.array(sequence, dtype=np.float32), axis=0)
        probs = model.predict(inp, verbose=0)[0]
        idx = int(np.argmax(probs))
        conf = float(probs[idx])
        word = str(labels[idx])
        recent.append(word)
        if len(recent) > SMOOTH_N:
            recent.pop(0)
        # Simple smoothing vote
        voted = max(set(recent), key=recent.count)
        if voted == word and conf >= CONF_THRESH and (time.time() - last_word_time) > 1.0:
            if not sentence or sentence[-1] != word:
                sentence.append(word)
                last_word_time = time.time()

    # HUD
    cv2.putText(frame, f"{word} ({conf:.2f})", (10, 40),
                cv2.FONT_HERSHEY_SIMPLEX, 1.2, (0,255,0), 3, cv2.LINE_AA)
    cv2.putText(frame, " ".join(sentence[-8:]), (10, 80),
                cv2.FONT_HERSHEY_SIMPLEX, 0.9, (255,255,255), 2, cv2.LINE_AA)

    draw_button(frame, btn_quit, "QUIT")
    cv2.imshow(WINDOW, frame)
    if cv2.waitKey(1) == 27:  # Esc optional
        break

cap.release()
cv2.destroyAllWindows()
