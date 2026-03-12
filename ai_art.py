import cv2
import mediapipe as mp
import numpy as np

# ------------------ Initialization ------------------
mp_hands = mp.solutions.hands
hands = mp_hands.Hands(
    max_num_hands=2,
    min_detection_confidence=0.8,
    min_tracking_confidence=0.8
)
mp_draw = mp.solutions.drawing_utils

cap = cv2.VideoCapture(0)

cap.set(3, 1280)  # resolution width
cap.set(4, 720)   # resolution height
cap.set(cv2.CAP_PROP_FPS, 30)  # Increase frame rate for smoother tracking

cv2.namedWindow("AI Art Painter", cv2.WINDOW_GUI_NORMAL)  # Fix window scaling
cv2.resizeWindow("AI Art Painter", 1280, 720)  # Set proper size
cv2.setUseOptimized(True)  # Enable OpenCV optimizations

# Persistent canvas for drawing.
canvas = None

# Variables for drawing.
prev_x, prev_y = None, None

# Default drawing settings.
current_color = (0, 0, 255)  # Red by default
# Marker opacity: one finger => fully opaque (1.0); two fingers => half opaque (0.5)


PALETTE_SIZE = 40
palette_colors = [
    ((10, 10), (10 + PALETTE_SIZE, 10 + PALETTE_SIZE), (255, 0, 0)),  # Blue
    ((60, 10), (60 + PALETTE_SIZE, 10 + PALETTE_SIZE), (0, 255, 0)),  # Green
    ((110, 10), (110 + PALETTE_SIZE, 10 + PALETTE_SIZE), (0, 0, 255)),  # Red
    ((160, 10), (160 + PALETTE_SIZE, 10 + PALETTE_SIZE), (0, 255, 255)),  # Yellow
    ((210, 10), (210 + PALETTE_SIZE, 10 + PALETTE_SIZE), (255, 0, 255)),  # Magenta
    ((260, 10), (260 + PALETTE_SIZE, 10 + PALETTE_SIZE), (255, 255, 0)),  # Cyan  # Black
    ((360, 10), (360 + PALETTE_SIZE, 10 + PALETTE_SIZE), (19, 69, 139))  # Brown
]

# Gesture counters and flags.
style_transfer_counter = 0
style_transferred = False
save_counter = 0
erase_counter = 0

# Thresholds (in frames) - now set to 0.5 seconds (approx 15 frames at 30 FPS).
ERASE_THRESHOLD = 15           # 0.5 sec for 5 fingers to clear canvas.
STYLE_TRANSFER_THRESHOLD = 15  # 0.5 sec for 3 fingers to trigger style transfer.
SAVE_THRESHOLD = 30            # Hold a fist (0 fingers) for ~1 second to save canvas.

# Mirror mode toggle.
mirror_mode = False

# ------------------ Main Loop ------------------
while cap.isOpened():
    ret, frame = cap.read()
    if not ret:
        break

    # Flip frame for natural interaction.
    frame = cv2.flip(frame, 1)
    h, w, _ = frame.shape

    # Initialize canvas if needed.
    if canvas is None:
        canvas = np.zeros_like(frame)

    # Draw the color palette on the frame.
    for top_left, bottom_right, color in palette_colors:
        cv2.rectangle(frame, top_left, bottom_right, color, -1)
        cv2.rectangle(frame, top_left, bottom_right, (255, 255, 255), 2)

    # Convert frame to RGB for MediaPipe.
    rgb_frame = cv2.cvtColor(frame, cv2.COLOR_BGR2RGB)
    results = hands.process(rgb_frame)

    if results.multi_hand_landmarks:
        for hand_landmarks in results.multi_hand_landmarks:
            mp_draw.draw_landmarks(frame, hand_landmarks, mp_hands.HAND_CONNECTIONS)
            landmarks = hand_landmarks.landmark

            # Get pixel coordinates for index finger and thumb.
            index_tip = landmarks[mp_hands.HandLandmark.INDEX_FINGER_TIP]
            ix, iy = int(index_tip.x * w), int(index_tip.y * h)
            thumb_tip = landmarks[mp_hands.HandLandmark.THUMB_TIP]
            tx, ty = int(thumb_tip.x * w), int(thumb_tip.y * h)

            # ------------------ Palette Selection ------------------
            for (tl, br, color) in palette_colors:
                x1, y1 = tl
                x2, y2 = br
                if x1 <= ix <= x2 and y1 <= iy <= y2:
                    current_color = color
                    cv2.putText(frame, "Color Selected", (x1, y2 + 20),
                                cv2.FONT_HERSHEY_SIMPLEX, 0.6, (255, 255, 255), 2)

            # ------------------ Finger State Calculation ------------------
            finger_states = []
            # Index finger: tip vs pip.
            if landmarks[mp_hands.HandLandmark.INDEX_FINGER_TIP].y < landmarks[mp_hands.HandLandmark.INDEX_FINGER_PIP].y:
                finger_states.append(1)
            else:
                finger_states.append(0)
            # Middle finger.
            if landmarks[mp_hands.HandLandmark.MIDDLE_FINGER_TIP].y < landmarks[mp_hands.HandLandmark.MIDDLE_FINGER_PIP].y:
                finger_states.append(1)
            else:
                finger_states.append(0)
            # Ring finger.
            if landmarks[mp_hands.HandLandmark.RING_FINGER_TIP].y < landmarks[mp_hands.HandLandmark.RING_FINGER_PIP].y:
                finger_states.append(1)
            else:
                finger_states.append(0)
            # Pinky.
            if landmarks[mp_hands.HandLandmark.PINKY_TIP].y < landmarks[mp_hands.HandLandmark.PINKY_PIP].y:
                finger_states.append(1)
            else:
                finger_states.append(0)

            non_thumb_count = sum(finger_states)
            # Determine thumb state (simple heuristic for right hand).
            thumb_extended = (landmarks[mp_hands.HandLandmark.THUMB_TIP].x < 
                              landmarks[mp_hands.HandLandmark.THUMB_IP].x)
            overall_count = non_thumb_count + (1 if thumb_extended else 0)
            # overall_count can be 0 to 5.

            # ------------------ Gesture-Based Actions ------------------
            # (1) Erase Canvas: Exactly 5 fingers held continuously for 0.5 sec.
            if overall_count == 5:
                erase_counter += 1
                if erase_counter > ERASE_THRESHOLD:
                    canvas = np.zeros_like(frame)
                    cv2.putText(frame, "Canvas Cleared", (50, 80),
                                cv2.FONT_HERSHEY_SIMPLEX, 1, (0, 0, 255), 2)
                    erase_counter = 0
                    prev_x, prev_y = None, None
                    style_transfer_counter = 0
                    save_counter = 0
            else:
                erase_counter = 0

            # (2) Style Transfer: Exactly 3 fingers held continuously for 0.5 sec.
            if overall_count == 3:
                style_transfer_counter += 1
                if style_transfer_counter > STYLE_TRANSFER_THRESHOLD and not style_transferred:
                    canvas = cv2.stylization(canvas, sigma_s=60, sigma_r=0.45)
                    cv2.putText(frame, "Style Transfer Applied", (50, 100),
                                cv2.FONT_HERSHEY_SIMPLEX, 1, (0, 0, 255), 2)
                    style_transferred = True
                    style_transfer_counter = 0
                prev_x, prev_y = None, None
            else:
                if overall_count != 3:
                    style_transfer_counter = 0

            # (3) Save Canvas: A fist (0 fingers) held for a duration.
            if overall_count == 0:
                save_counter += 1
                if save_counter > SAVE_THRESHOLD:
                    cv2.imwrite("ai_art.png", canvas)
                    cv2.putText(frame, "Canvas Saved", (50, 180),
                                cv2.FONT_HERSHEY_SIMPLEX, 1, (0, 255, 255), 2)
                    save_counter = 0
                prev_x, prev_y = None, None
            # (4) Opacity Control: Exactly 4 fingers (optional).
            elif overall_count == 4:
                current_opacity = np.interp(iy, [0, h], [0.2, 1.0])
                cv2.putText(frame, f"Opacity: {current_opacity:.2f}", (50, 140),
                            cv2.FONT_HERSHEY_SIMPLEX, 1, (255, 255, 255), 2)
                prev_x, prev_y = None, None
            # (5) Drawing Mode: One or Two fingers.
            elif overall_count in [1, 2]:
                # Avoid drawing if hand is over the palette area.
                in_palette = False
                for (tl, br, _) in palette_colors:
                    x1, y1 = tl
                    x2, y2 = br
                    if x1 <= ix <= x2 and y1 <= iy <= y2:
                        in_palette = True
                        break

                if not in_palette:
                    # Marker opacity control:
                    # One finger: fully opaque (1.0); Two fingers: 0.5 opacity.
                    if overall_count == 1:
                        current_opacity = 1.0
                    elif overall_count == 2:
                        current_opacity = 0.5

                    # Determine brush thickness.
                    if overall_count == 2:
                        distance_pixels = np.sqrt((ix - tx) ** 2 + (iy - ty) ** 2)
                        # Map distance from [20, 200] pixels to thickness between 5 and 45.
                        brush_thickness = int(np.interp(distance_pixels, [20, 200], [5, 45]))
                    else:
                        brush_thickness = 15  # Default thickness for one-finger drawing

                    overlay = np.zeros_like(canvas)
                    if prev_x is None or prev_y is None:
                        prev_x, prev_y = ix, iy

                    cv2.line(overlay, (prev_x, prev_y), (ix, iy), current_color, thickness=brush_thickness)

                    # For two-finger drawing, add an enhanced spray effect when moving fast.
                    if overall_count == 2:
                        velocity = np.sqrt((ix - prev_x) ** 2 + (iy - prev_y) ** 2)
                        if velocity > 30:
                            for i in range(20):
                                offset_x = np.random.randint(-20, 21)
                                offset_y = np.random.randint(-20, 21)
                                cv2.circle(overlay, (ix + offset_x, iy + offset_y),
                                           radius=max(1, brush_thickness // 6),
                                           color=current_color, thickness=-1)

                    # Blend overlay with canvas using current opacity.
                    canvas = cv2.addWeighted(canvas, 1.0, overlay, current_opacity, 0)

                    # Mirror mode drawing.
                    if mirror_mode:
                        overlay_mirror = np.zeros_like(canvas)
                        mx1 = w - prev_x
                        mx2 = w - ix
                        cv2.line(overlay_mirror, (mx1, prev_y), (mx2, iy), current_color, thickness=brush_thickness)
                        if overall_count == 2 and velocity > 30:
                            for i in range(20):
                                offset_x = np.random.randint(-20, 21)
                                offset_y = np.random.randint(-20, 21)
                                cv2.circle(overlay_mirror, (w - ix + offset_x, iy + offset_y),
                                           radius=max(1, brush_thickness // 6),
                                           color=current_color, thickness=-1)
                        canvas = cv2.addWeighted(canvas, 1.0, overlay_mirror, current_opacity, 0)

                    prev_x, prev_y = ix, iy
                    style_transfer_counter = 0
                    save_counter = 0
                else:
                    prev_x, prev_y = None, None
            else:
                prev_x, prev_y = None, None
                style_transfer_counter = 0
                save_counter = 0

    else:
        prev_x, prev_y = None, None

    # ------------------ Display and Mirror Mode Toggle ------------------
    combined = cv2.add(frame, canvas)


    cv2.imshow("AI Art Painter", combined)

    key = cv2.waitKey(1) & 0xFF
    if key == ord('q'):
        break
    elif key == ord('m'):
        mirror_mode = not mirror_mode
        mode_text = "Mirror ON" if mirror_mode else "Mirror OFF"
        cv2.putText(combined, mode_text, (50, 220),
                    cv2.FONT_HERSHEY_SIMPLEX, 1, (255, 255, 255), 2)

cap.release()
cv2.destroyAllWindows()