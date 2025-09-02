import numpy as np
import cv2 as cv

# Abre a câmera (0 = webcam padrão)
cap = cv.VideoCapture(1)

if not cap.isOpened():
    print("Erro ao abrir a câmera.")
    exit()

# Variáveis para os valores de threshold (inicializadas)
downblue, downgreen, downred = 50, 50, 50  # Valores padrão
upblue, upgreen, upred = 150, 150, 150     # Valores padrão

# Primeiro loop: captura os valores do pixel central
capture_mode = True
while capture_mode:
    ret, frame = cap.read()
    if not ret:
        print("Falha ao capturar frame.")
        break
    
    altura, largura, _ = frame.shape
    centrox, centroy = largura // 2, altura // 2
    
    b, g, r = frame[centroy, centrox]

    cv.circle(frame, (centrox, centroy), 5, (0, 255, 0), -1)
    cv.putText(frame, f"R:{r} G:{g} B:{b}", (10, 30), cv.FONT_HERSHEY_SIMPLEX, 1, (0, 255, 0), 2)
    cv.putText(frame, "Pressione 'c' para capturar ou 'q' para sair", (10, 70), cv.FONT_HERSHEY_SIMPLEX, 0.7, (0, 255, 0), 2)

    cv.imshow("Camera - Pixel Central", frame)
    
    key = cv.waitKey(1) & 0xFF
    if key == ord('c'):
        # Calcula os valores de threshold
        downred = 0 if r < 70 else r - 70
        downgreen = 0 if g < 70 else g - 70
        downblue = 0 if b < 70 else b - 70
        
        upred = 255 if r > 185 else r + 70
        upgreen = 255 if g > 185 else g + 70
        upblue = 255 if b > 185 else b + 70
        
        print(f"Valores capturados: R:{r}, G:{g}, B:{b}")
        print(f"Threshold inferior: [{downblue}, {downgreen}, {downred}]")
        print(f"Threshold superior: [{upblue}, {upgreen}, {upred}]")
        capture_mode = False  # Sai do primeiro loop
        
    elif key == ord('q'):
        cap.release()
        cv.destroyAllWindows()
        exit()

# Fecha a janela do primeiro loop
cv.destroyWindow("Camera - Pixel Central")

# Segundo loop: aplica o threshold com os valores capturados
print("Aplicando threshold...")
while True:
    ret, frame = cap.read()
    if not ret:
        print("Falha ao capturar frame.")
        break

    # Aplica o threshold - CORRIGIDO: garante que são arrays numpy uint8
    lower_bound = np.array([downblue, downgreen, downred], dtype=np.uint8)
    upper_bound = np.array([upblue, upgreen, upred], dtype=np.uint8)
    
    frame2 = cv.inRange(frame, lower_bound, upper_bound)
    
    # DEBUG: Mostra a imagem binarizada
    cv.imshow("DEBUG - Imagem Binarizada", frame2)
    
    contours, _ = cv.findContours(frame2, cv.RETR_EXTERNAL, cv.CHAIN_APPROX_SIMPLE)
    
    # Cria cópia do frame original
    frame_with_borders = frame.copy()
    
    # Desenha bordas verdes em todos os contornos
    cv.drawContours(frame_with_borders, contours, -1, (0, 255, 0), 2)
        
    cv.imshow("Camera - Threshold Aplicado", frame_with_borders)

    # Pressione 'q' para sair
    if cv.waitKey(1) & 0xFF == ord('q'):
        break

cap.release()
cv.destroyAllWindows()