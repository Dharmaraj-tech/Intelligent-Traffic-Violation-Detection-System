import cv2
import time

# Load video
cap = cv2.VideoCapture("traffic.mp4")

# Background subtractor
fgbg = cv2.createBackgroundSubtractorMOG2()

plate_count = 0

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
        if cv2.contourArea(cnt) < 2500:
            continue

        x, y, w, h = cv2.boundingRect(cnt)

        # Draw vehicle box
        cv2.rectangle(frame, (x,y), (x+w,y+h), (0,255,0), 2)

        # Assume number plate is lower middle part of vehicle
        plate_x = x + w // 4
        plate_y = y + h // 2
        plate_w = w // 2
        plate_h = h // 4

        plate_img = frame[plate_y:plate_y+plate_h, plate_x:plate_x+plate_w]

        if plate_img.size > 0:
            plate_count += 1
            filename = f"plate_{plate_count}.jpg"
            cv2.imwrite(filename, plate_img)

            cv2.putText(frame, "NUMBER PLATE CAPTURED",
                        (x, y-10),
                        cv2.FONT_HERSHEY_SIMPLEX,
                        0.6, (0,0,255), 2)

    cv2.imshow("Number Plate Capture", frame)

    if cv2.waitKey(30) & 0xFF == 27:
        break

cap.release()
cv2.destroyAllWindows()
