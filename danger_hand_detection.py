import cv2
import numpy as np
import time

# -----------------------------
# CONFIG
# -----------------------------
# Distance thresholds in pixels (tune these)
SAFE_THRESHOLD = 150     # > this = SAFE
WARNING_THRESHOLD = 60   # between WARNING_THRESHOLD and SAFE_THRESHOLD = WARNING
# <= WARNING_THRESHOLD = DANGER

MIN_HAND_AREA = 3000     # ignore tiny blobs/noise (tune as needed)

# -----------------------------
# HELPER: classify distance -> state
# -----------------------------
def classify_state(distance_to_boundary):
    """
    distance_to_boundary: positive if hand is on the SAFE side of the boundary,
    near zero or negative if touching/crossing.
    """
    if distance_to_boundary is None:
        return "SAFE"

    if distance_to_boundary > SAFE_THRESHOLD:
        return "SAFE"
    elif distance_to_boundary > WARNING_THRESHOLD:
        return "WARNING"
    else:
        return "DANGER"


# -----------------------------
# MAIN
# -----------------------------
def main():
    cap = cv2.VideoCapture(0)
    if not cap.isOpened():
        print("Could not open camera")
        return

    prev_time = time.time()

    while True:
        ret, frame = cap.read()
        if not ret:
            break

        # Mirror the image for more natural interaction
        frame = cv2.flip(frame, 1)
        original = frame.copy()

        h, w = frame.shape[:2]

        # Define a virtual boundary (a vertical bar on the right side of the screen)
        boundary_x = int(w * 0.7)  # 70% of width
        boundary_width = 40

        # -----------------------------
        # HAND SEGMENTATION (YCrCb skin detection)
        # -----------------------------
        ycrcb = cv2.cvtColor(frame, cv2.COLOR_BGR2YCrCb)
        # Generic skin color range (may need tuning for your lighting/skin tone)
        lower = np.array([0, 133, 77], dtype=np.uint8)
        upper = np.array([255, 173, 127], dtype=np.uint8)
        mask = cv2.inRange(ycrcb, lower, upper)

        # Morphological filtering to clean up the mask
        mask = cv2.GaussianBlur(mask, (5, 5), 0)
        kernel = np.ones((5, 5), np.uint8)
        mask = cv2.erode(mask, kernel, iterations=1)
        mask = cv2.dilate(mask, kernel, iterations=2)

        # -----------------------------
        # FIND LARGEST CONTOUR (assumed hand)
        # -----------------------------
        contours, _ = cv2.findContours(mask, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)

        hand_center = None
        distance_to_boundary = None

        if contours:
            # Largest contour by area
            largest = max(contours, key=cv2.contourArea)
            area = cv2.contourArea(largest)

            if area > MIN_HAND_AREA:
                # Draw contour
                cv2.drawContours(frame, [largest], -1, (255, 0, 0), 2)

                # Convex hull (optional, mostly cosmetic)
                hull = cv2.convexHull(largest)
                cv2.drawContours(frame, [hull], -1, (0, 255, 255), 2)

                # Compute centroid of the hand
                M = cv2.moments(largest)
                if M["m00"] != 0:
                    cx = int(M["m10"] / M["m00"])
                    cy = int(M["m01"] / M["m00"])
                    hand_center = (cx, cy)

                    # Draw the centroid
                    cv2.circle(frame, hand_center, 7, (0, 255, 0), -1)
                    cv2.putText(frame, "Hand", (cx - 20, cy - 20),
                                cv2.FONT_HERSHEY_SIMPLEX, 0.6, (0, 255, 0), 2)

                    # Distance from hand center to virtual boundary's left edge
                    # Positive = hand is to the left (safe side)
                    # Zero/negative = touching/crossing
                    distance_to_boundary = boundary_x - cx

        # -----------------------------
        # CLASSIFY STATE
        # -----------------------------
        state = classify_state(distance_to_boundary)

        # Colors for different states (B, G, R)
        if state == "SAFE":
            state_color = (0, 255, 0)       # green
        elif state == "WARNING":
            state_color = (0, 255, 255)     # yellow
        else:
            state_color = (0, 0, 255)       # red

        # Draw the virtual boundary bar
        cv2.rectangle(
            frame,
            (boundary_x, 0),
            (boundary_x + boundary_width, h),
            state_color,
            2
        )

        # Slightly transparent fill for boundary region (for better perception)
        overlay = frame.copy()
        cv2.rectangle(
            overlay,
            (boundary_x, 0),
            (boundary_x + boundary_width, h),
            state_color,
            -1
        )
        alpha = 0.2
        frame = cv2.addWeighted(overlay, alpha, frame, 1 - alpha, 0)

        # -----------------------------
        # TEXT OVERLAYS
        # -----------------------------
        # State text
        cv2.putText(frame,
                    f"STATE: {state}",
                    (20, 40),
                    cv2.FONT_HERSHEY_SIMPLEX,
                    1.0,
                    state_color,
                    3)

        # Distance info (if available)
        if distance_to_boundary is not None:
            cv2.putText(frame,
                        f"Distance to boundary: {int(distance_to_boundary)} px",
                        (20, h - 20),
                        cv2.FONT_HERSHEY_SIMPLEX,
                        0.6,
                        (255, 255, 255),
                        2)

        # "DANGER DANGER" big warning
        if state == "DANGER":
            cv2.putText(frame,
                        "DANGER DANGER",
                        (int(w * 0.15), int(h * 0.5)),
                        cv2.FONT_HERSHEY_SIMPLEX,
                        2.0,
                        (0, 0, 255),
                        5)

        # -----------------------------
        # FPS CALC
        # -----------------------------
        current_time = time.time()
        fps = 1.0 / (current_time - prev_time)
        prev_time = current_time

        cv2.putText(frame,
                    f"FPS: {fps:.1f}",
                    (w - 150, 40),
                    cv2.FONT_HERSHEY_SIMPLEX,
                    0.7,
                    (255, 255, 255),
                    2)

        # -----------------------------
        # SHOW RESULT
        # -----------------------------
        cv2.imshow("Hand Danger Zone Demo", frame)
        # Optional: show mask window for debugging threshold
        # cv2.imshow("Skin Mask", mask)

        key = cv2.waitKey(1) & 0xFF
        if key == ord('q'):
            break

    cap.release()
    cv2.destroyAllWindows()


if __name__ == "__main__":
    main()
