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
        
        # ENCONTRA TODOS OS PONTOS DE BAIXO (Y MÁXIMO)
        y_values = black_pixels[:, 0, 1]
        y_max = np.max(y_values)
        pontos_baixo = black_pixels[y_values == y_max]
        x_medio_baixo = int(np.mean(pontos_baixo[:, 0, 0]))
        
        # ENCONTRA TODOS OS PONTOS DE CIMA (Y MÍNIMO)
        y_min = np.min(y_values)
        pontos_cima = black_pixels[y_values == y_min]
        x_medio_cima = int(np.mean(pontos_cima[:, 0, 0]))
        
        # Desenha os pontos médios
        cv.circle(frame, (x_medio_baixo, y_max), 8, (0, 0, 255), -1)  # Vermelho (baixo)
        cv.circle(frame, (x_medio_cima, y_min), 8, (255, 0, 0), -1)    # Azul (cima)
        
        # Desenha a linha entre os pontos médios
        cv.line(frame, (x_medio_baixo, y_max), (x_medio_cima, y_min), (100, 100, 255), 5)
        
    cv.drawContours(frame, contours, -1, (0, 255, 0), 2)
    cv.imshow("teste", frame)

    key = cv.waitKey(1) & 0xFF
    if key == ord("q"):
        break

cap.release()
cv.destroyAllWindows()