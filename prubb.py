import os
import cv2
from ultralytics import YOLO

# ---------------- CONFIG -----------------
MODELO_PATH = "runs/detect/train3/weights/best.pt"  # tu modelo entrenado
CARPETA_PRUEBA = "imagenes_prueba"                  # imágenes para probar
OUTPUT_DIR = "resultados_prueba"                     # carpeta donde se guardan resultados
os.makedirs(OUTPUT_DIR, exist_ok=True)

# ---------------- CARGAR MODELO -----------------
if os.path.exists(MODELO_PATH):
    print(f"[INFO] Modelo cargado correctamente: {MODELO_PATH}")
    modelo = YOLO(MODELO_PATH)
else:
    print("[ERROR] No se encontró el modelo, asegúrate de entrenarlo primero.")
    exit(1)

# ---------------- PROBAR IMÁGENES -----------------
imagenes = [f for f in os.listdir(CARPETA_PRUEBA) if f.lower().endswith(('.jpg', '.png'))]

if not imagenes:
    print(f"[ERROR] No se encontraron imágenes en '{CARPETA_PRUEBA}'")
    exit(1)

for img_name in imagenes:
    ruta = os.path.join(CARPETA_PRUEBA, img_name)
    imagen = cv2.imread(ruta)
    if imagen is None:
        print(f"[WARN] No se pudo abrir la imagen: {img_name}")
        continue

    # Detección
    resultados = modelo(imagen)

    # Dibujar cajas
    for r, cls in zip(resultados[0].boxes.xyxy.cpu().numpy(), resultados[0].boxes.cls.cpu().numpy()):
        x1, y1, x2, y2 = r.astype(int)
        label = f"Clase {int(cls)}"  # Aquí puedes mapear al nombre real de tu clase
        cv2.rectangle(imagen, (x1, y1), (x2, y2), (0, 0, 255), 2)
        cv2.putText(imagen, label, (x1, y1-10),
                    cv2.FONT_HERSHEY_SIMPLEX, 0.7, (0, 255, 0), 2)

    # Guardar imagen procesada
    cv2.imwrite(os.path.join(OUTPUT_DIR, img_name), imagen)
    print(f"[INFO] Procesada: {img_name}")

print(f"[INFO] Todas las imágenes procesadas. Resultados en '{OUTPUT_DIR}'")
