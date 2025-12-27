import cv2
import time

# Load video
cap = cv2.VideoCapture("traffic.mp4")

# Background subtractor
fgbg = cv2.createBackgroundSubtractorMOG2()

# Stop line position (Y-axis)
STOP_LINE = 300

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

    # Draw stop line
    cv2.line(frame, (0, STOP_LINE), (frame.shape[1], STOP_LINE), (0,0,255), 2)

    for cnt in contours:
        if cv2.contourArea(cnt) < 2000:
            continue

        x, y, w, h = cv2.boundingRect(cnt)
        cx = x + w // 2
        cy = y + h // 2

        cv2.rectangle(frame, (x,y), (x+w,y+h), (0,255,0), 2)
        cv2.circle(frame, (cx,cy), 4, (255,0,0), -1)

        # Signal jump detection
        if cy < STOP_LINE:
            cv2.putText(frame, "SIGNAL JUMP!",
                        (x, y-10),
                        cv2.FONT_HERSHEY_SIMPLEX,
                        0.8, (0,0,255), 2)

            # Save evidence
            cv2.imwrite(f"violation_{time.time()}.jpg", frame)

    cv2.imshow("Traffic Violation Detection", frame)

    if cv2.waitKey(30) & 0xFF == 27:
        break

cap.release()
cv2.destroyAllWindows()
