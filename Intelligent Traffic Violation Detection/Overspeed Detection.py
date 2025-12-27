import cv2
import time
import math

# Load video
cap = cv2.VideoCapture("traffic.mp4")

# Speed limit (pixel/second - adjustable)
SPEED_LIMIT = 120  

# Background subtractor to detect moving vehicles
fgbg = cv2.createBackgroundSubtractorMOG2()

prev_center = None
prev_time = None

while True:
    ret, frame = cap.read()
    if not ret:
        break

    gray = cv2.cvtColor(frame, cv2.COLOR_BGR2GRAY)
    fgmask = fgbg.apply(gray)

    # Remove noise
    kernel = cv2.getStructuringElement(cv2.MORPH_RECT, (5,5))
    fgmask = cv2.morphologyEx(fgmask, cv2.MORPH_OPEN, kernel)

    contours, _ = cv2.findContours(fgmask, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)

    for cnt in contours:
        if cv2.contourArea(cnt) < 2000:
            continue

        x, y, w, h = cv2.boundingRect(cnt)
        cx = x + w // 2
        cy = y + h // 2

        curr_time = time.time()

        if prev_center is not None:
            # Distance in pixels
            distance = math.sqrt((cx - prev_center[0])**2 + (cy - prev_center[1])**2)

            # Time difference
            time_diff = curr_time - prev_time

            if time_diff > 0:
                speed = distance / time_diff  # pixel/sec

                # Display speed
                cv2.putText(frame, f"Speed: {int(speed)}",
                            (x, y-10),
                            cv2.FONT_HERSHEY_SIMPLEX, 0.6, (255,255,0), 2)

                # Overspeed detection
                if speed > SPEED_LIMIT:
                    cv2.putText(frame, "OVERSPEEDING!",
                                (x, y-30),
                                cv2.FONT_HERSHEY_SIMPLEX, 0.8, (0,0,255), 2)

        prev_center = (cx, cy)
        prev_time = curr_time

        cv2.rectangle(frame, (x,y), (x+w,y+h), (0,255,0), 2)
        cv2.circle(frame, (cx,cy), 4, (255,0,0), -1)

    cv2.imshow("Overspeed Detection", frame)

    if cv2.waitKey(30) & 0xFF == 27:
        break

cap.release()
cv2.destroyAllWindows()
