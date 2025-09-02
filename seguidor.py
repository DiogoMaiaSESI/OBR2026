import numpy as np
import cv2 as cv

cap = cv.VideoCapture(1)

if not cap.isOpened():
    print("Camera could not open")
    exit()

while True:
    ret, frame = cap.read()

    if not ret:
        print("Could not take frame")
        break
    
    grayscale = cv.cvtColor(frame, cv.COLOR_BGR2GRAY)

    ret2, binary = cv.threshold(grayscale, 100, 255, cv.THRESH_BINARY)

    mask = (binary == 0).astype(np.uint8) * 255

    contours, _ = cv.findContours(mask, cv.RETR_EXTERNAL, cv.CHAIN_APPROX_SIMPLE)

    if len(contours) > 0:
        black_pixels = np.vstack(contours)
        line_start = black_pixels[np.argmax(black_pixels[:,0,1])]
        line_end = black_pixels[np.argmin(black_pixels[:,0,1])]
        x, y = line_start[0]
        x2, y2 = line_end[0]
        cv.circle(frame, (x, y), 8, (0, 0, 255), -1)
        cv.circle(frame, (x2, y2), 8, (255, 0, 0), -1)
    
    cv.drawContours(frame, contours, -1, (0, 255, 0), 2)

    cv.imshow("teste", frame)

    key = cv.waitKey(1) & 0xFF

    if key == ord("q"):
        break

cap.release()
cv.destroyAllWindows()