import os, time, cv2, numpy as np, mediapipe as mp

# ========= Config =========
DATA_DIR   = "data"
SEQ_LEN    = 20               # frames per sequence (match your live_predict/train)
COUNTDOWN  = 2.0              # seconds before recording starts after you click START
WINDOW     = "Collect Data — click buttons"

# ========= One-time label input =========
label = input("\n👉 Enter sign label: ").strip().lower()
save_dir = os.path.join(DATA_DIR, label)
os.makedirs(save_dir, exist_ok=True)
print(f"\n✅ Collecting for '{label}' → {save_dir}")
print("Use the on-screen buttons. Recording auto-saves after SEQ_LEN frames.\n")

# ========= MediaPipe Hands =========
mp_hands = mp.solutions.hands
mp_draw  = mp.solutions.drawing_utils
hands = mp_hands.Hands(
    max_num_hands=2,
    min_detection_confidence=0.7,
    min_tracking_confidence=0.7
)

# ========= UI helpers =========
def draw_btn(img, rect, text, fill=(60,60,60), border=(25,25,25)):
    x1,y1,x2,y2 = rect
    cv2.rectangle(img, (x1,y1), (x2,y2), fill, -1, cv2.LINE_AA)
    cv2.rectangle(img, (x1,y1), (x2,y2), border, 2, cv2.LINE_AA)
    (tw,th), _ = cv2.getTextSize(text, cv2.FONT_HERSHEY_SIMPLEX, 0.8, 2)
    cx = x1 + (x2-x1 - tw)//2
    cy = y1 + (y2-y1 + th)//2
    cv2.putText(img, text, (cx, cy), cv2.FONT_HERSHEY_SIMPLEX, 0.8,
                (255,255,255), 2, cv2.LINE_AA)

def hand_vec_from_results(res):
    """
    Return a 126-length vector = [Left(63) + Right(63)] using handedness.
    If only one hand: pad the other with zeros. If none: all zeros.
    """
    L = [0.0]*63
    R = [0.0]*63
    if res.multi_hand_landmarks and res.multi_handedness:
        # multi_hand_landmarks and multi_handedness are aligned lists
        for lm, handed in zip(res.multi_hand_landmarks, res.multi_handedness):
            which = handed.classification[0].label  # "Left" or "Right"
            vec = [v for p in lm.landmark for v in (p.x, p.y, p.z)]
            if which.lower().startswith("left"):  L = vec
            else:                                  R = vec
    return L + R  # 63 + 63 = 126

# ========= State =========
cap = cv2.VideoCapture(0)
cv2.namedWindow(WINDOW)

recording = False
countdown_active = False
countdown_end = 0.0
sequence = []
saved_count = 0
status_msg = ""
status_until = 0.0

# Buttons (computed each frame based on window size)
btn_start = (10, 10, 160, 60)
btn_stop  = (180, 10, 330, 60)
btn_quit  = (350, 10, 500, 60)

def on_mouse(event, x, y, flags, param):
    global recording, countdown_active, countdown_end, sequence, status_msg, status_until
    if event == cv2.EVENT_LBUTTONDOWN:
        x1,y1,x2,y2 = btn_start
        if x1 <= x <= x2 and y1 <= y <= y2 and not recording and not countdown_active:
            # START pressed → begin countdown
            countdown_active = True
            countdown_end = time.time() + COUNTDOWN
            status_msg = f"Starting in {int(COUNTDOWN)}..."
            status_until = time.time() + 1.0

        x1,y1,x2,y2 = btn_stop
        if x1 <= x <= x2 and y1 <= y <= y2:
            # STOP pressed → end recording; save only if enough frames
            if recording:
                recording = False
                if len(sequence) >= SEQ_LEN:
                    arr = np.array(sequence[:SEQ_LEN], dtype=np.float32)
                    out = os.path.join(save_dir, f"{label}_{saved_count:04d}.npy")
                    np.save(out, arr)
                    print(f"💾 Saved {out} ({arr.shape})")
                    status_msg = f"Saved {os.path.basename(out)}"
                    status_until = time.time() + 1.5
                    sequence.clear()
                else:
                    sequence.clear()
                    status_msg = "Stopped early — not saved"
                    status_until = time.time() + 1.5
            else:
                # If not recording, clear any partial
                sequence.clear()
                status_msg = "Idle"
                status_until = time.time() + 1.0

        x1,y1,x2,y2 = btn_quit
        if x1 <= x <= x2 and y1 <= y <= y2:
            # QUIT pressed
            cv2.destroyAllWindows()
            cap.release()
            os._exit(0)

cv2.setMouseCallback(WINDOW, on_mouse)

# ========= Main loop =========
while True:
    ok, frame = cap.read()
    if not ok:
        break
    frame = cv2.flip(frame, 1)
    h,w = frame.shape[:2]

    # Reposition buttons bottom-left
    pad, btn_h, btn_w, gap = 10, 50, 150, 10
    y1 = h - btn_h - pad
    btn_start = (pad, y1, pad+btn_w, y1+btn_h)
    btn_stop  = (pad+btn_w+gap, y1, pad+2*btn_w+gap, y1+btn_h)
    btn_quit  = (pad+2*btn_w+2*gap, y1, pad+3*btn_w+2*gap, y1+btn_h)

    # Draw buttons
    draw_btn(frame, btn_start, "START", (0,120,0) if not recording and not countdown_active else (80,80,80))
    draw_btn(frame, btn_stop,  "STOP/SAVE", (0,0,120) if recording else (80,80,80))
    draw_btn(frame, btn_quit,  "QUIT", (120,0,0))

    # Process hands
    rgb = cv2.cvtColor(frame, cv2.COLOR_BGR2RGB)
    res = hands.process(rgb)

    # Draw landmarks for visualization
    if res.multi_hand_landmarks:
        for lm in res.multi_hand_landmarks:
            mp_draw.draw_landmarks(frame, lm, mp_hands.HAND_CONNECTIONS)

    # Countdown logic
    if countdown_active:
        remaining = countdown_end - time.time()
        if remaining > 0:
            txt = f"{int(np.ceil(remaining))}"
            (tw,th), _ = cv2.getTextSize(txt, cv2.FONT_HERSHEY_SIMPLEX, 3, 6)
            cv2.putText(frame, txt, (w//2 - tw//2, h//2 + th//2),
                        cv2.FONT_HERSHEY_SIMPLEX, 3, (0,0,255), 6, cv2.LINE_AA)
        else:
            countdown_active = False
            recording = True
            sequence.clear()
            status_msg = "Recording..."
            status_until = time.time() + 1.0

    # Assemble vector and record
    vec126 = hand_vec_from_results(res)

    if recording:
        sequence.append(vec126)
        cv2.putText(frame, f"REC {len(sequence)}/{SEQ_LEN}", (10, 40),
                    cv2.FONT_HERSHEY_SIMPLEX, 1.0, (0,0,255), 3, cv2.LINE_AA)

        # Auto-save when full
        if len(sequence) >= SEQ_LEN:
            arr = np.array(sequence[:SEQ_LEN], dtype=np.float32)
            out = os.path.join(save_dir, f"{label}_{saved_count:04d}.npy")
            np.save(out, arr)
            saved_count += 1
            recording = False
            sequence.clear()
            status_msg = f"Saved {os.path.basename(out)}"
            status_until = time.time() + 1.5
            print(f"💾 Saved {out} ({arr.shape})")

    # HUD info
    cv2.putText(frame, f"Saved: {saved_count}", (10, 80),
                cv2.FONT_HERSHEY_SIMPLEX, 0.8, (255,255,255), 2, cv2.LINE_AA)

    # Temporary status messages
    if time.time() < status_until:
        cv2.putText(frame, status_msg, (10, 120),
                    cv2.FONT_HERSHEY_SIMPLEX, 0.8, (255,255,0), 2, cv2.LINE_AA)

    cv2.imshow(WINDOW, frame)

    # Keep UI responsive (Esc still closes if it works on your system)
    k = cv2.waitKey(1)
    if k == 27:  # Esc (optional)
        break

cap.release()
cv2.destroyAllWindows()
