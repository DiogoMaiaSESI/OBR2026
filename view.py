from ultralytics import YOLO
import cv2 as cv
import time

# Carrega o modelo YOLOv8n (pode trocar por yolov8n.pt ou seu próprio .pt treinado)
model = YOLO("yolov8n_100e.pt")

# Abre a câmera (0 = webcam padrão; no Raspberry pode ser 0, 1 ou cv.CAP_V4L2 dependendo do setup)
cap = cv.VideoCapture(0)

if not cap.isOpened():
    print("Erro ao acessar a câmera.")
    exit()

while True:
    ret, frame = cap.read()
    if not ret:
        print("Falha ao capturar frame.")
        break

    start = time.time()

    # Faz a inferência
    results = model(frame, verbose=False)

    # Renderiza as detecções no frame
    annotated_frame = results[0].plot()

    end = time.time()
    fps = 1 / (end - start)

    # Mostra FPS no canto superior esquerdo
    cv.putText(annotated_frame, f"FPS: {fps:.2f}", (10, 30),
                cv.FONT_HERSHEY_SIMPLEX, 1, (0, 255, 0), 2)

    cv.imshow("YOLOv8n - Camera", annotated_frame)

    # Pressione 'q' para sair
    if cv.waitKey(1) & 0xFF == ord('q'):
        break

cap.release()
cv.destroyAllWindows()
