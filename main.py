import os
import time
import base64
import datetime
import requests
import cv2
import torch
from flask import Flask, render_template
from flask_socketio import SocketIO
from ultralytics import YOLO
from deep_sort_realtime.deepsort_tracker import DeepSort

# ---------------- CONFIG ----------------
CAPTURAS_DIR = "personasrobando"
os.makedirs(CAPTURAS_DIR, exist_ok=True)

TELEGRAM_TOKEN = "8146391695:AAEEISCO5Jb4JwNR_HpcDNjFneI7smb0etY"  # cámbialo por el tuyo
TELEGRAM_CHAT_ID = "5645093385"

CONF_THRESHOLD = 0.7
MIN_WIDTH, MIN_HEIGHT = 50, 50
MIN_TRACK_FRAMES = 5
FRAME_SKIP = 3              # Procesar YOLO cada 3 frames
FRAME_SIZE = (640, 360)     # Resolución uniforme para detección y dashboard

# ---------------- FLASK -----------------
app = Flask(__name__)
socketio = SocketIO(app, cors_allowed_origins="*")

# ---------------- FUNCIONES -----------------
def limpiar_fotos_antiguas():
    ahora = time.time()
    limite = 30 * 24 * 60 * 60
    for archivo in os.listdir(CAPTURAS_DIR):
        ruta = os.path.join(CAPTURAS_DIR, archivo)
        if os.path.isfile(ruta) and ahora - os.path.getmtime(ruta) > limite:
            os.remove(ruta)
            print(f"[INFO] Foto eliminada: {ruta}")

def enviar_telegram(img, bbox, track_id, reincidencia=False):
    x1, y1, x2, y2 = bbox
    frame_copia = img.copy()
    cv2.rectangle(frame_copia, (x1, y1), (x2, y2), (0, 0, 255), 3)
    ruta_original = f"{CAPTURAS_DIR}/sospechoso_{track_id}_{int(time.time())}.jpg"
    cv2.imwrite(ruta_original, frame_copia)

    mensaje = "Persona sospechosa de robo" if not reincidencia else "¡Reincidencia detectada de robo!"
    url = f"https://api.telegram.org/bot{TELEGRAM_TOKEN}/sendPhoto"
    with open(ruta_original, "rb") as f:
        try:
            requests.post(url, data={"chat_id": TELEGRAM_CHAT_ID, "caption": mensaje}, files={"photo": f}, timeout=5)
        except requests.exceptions.RequestException as e:
            print(f"[ERROR] No se pudo enviar a Telegram: {e}")
    limpiar_fotos_antiguas()

def procesar_camara(modelo_yolo):
    tracker = DeepSort(max_age=30)
    sospechosos_db = {}
    cap = cv2.VideoCapture(0)  # Cambia a tu RTSP si corresponde
    contador_frames = 0

    while True:
        ret, frame = cap.read()
        if not ret:
            continue

        # Redimensionar frame
        frame = cv2.resize(frame, FRAME_SIZE)

        # ---------------- STREAMING AL DASHBOARD ----------------
        _, buffer = cv2.imencode(".jpg", frame, [int(cv2.IMWRITE_JPEG_QUALITY), 60])
        frame_b64 = base64.b64encode(buffer).decode("utf-8")
        socketio.emit("video_frame", {"frame": frame_b64})
        socketio.sleep(0.03)  # ~30 FPS

        # ---------------- DETECCIÓN CADA X FRAMES ----------------
        contador_frames += 1
        if contador_frames % FRAME_SKIP != 0:
            continue

        with torch.no_grad():
            results = modelo_yolo(frame, verbose=False)

        detecciones = []
        for r, cls, conf in zip(results[0].boxes.xyxy.cpu().numpy(),
                                results[0].boxes.cls.cpu().numpy(),
                                results[0].boxes.conf.cpu().numpy()):
            if int(cls) == 0 and conf >= CONF_THRESHOLD:
                x1, y1, x2, y2 = r.astype(int)
                w, h = x2 - x1, y2 - y1
                if w >= MIN_WIDTH and h >= MIN_HEIGHT:
                    detecciones.append(([x1, y1, w, h], conf, "robo"))

        # ---------------- TRACKING ----------------
        tracks = tracker.update_tracks(detecciones, frame=frame)
        for track in tracks:
            if not track.is_confirmed():
                continue
            track_id = track.track_id
            x1, y1, x2, y2 = map(int, track.to_ltrb())

            # Registrar reincidencia
            reincidencia = False
            if track_id in sospechosos_db:
                ultima = sospechosos_db[track_id]["ultima"]
                if (datetime.datetime.now() - ultima).days <= 30:
                    reincidencia = True

            if track_id not in sospechosos_db:
                sospechosos_db[track_id] = {"ultima": datetime.datetime.now(), "frames": 1, "alerta_enviada": False}
            else:
                sospechosos_db[track_id]["frames"] += 1

            info = sospechosos_db[track_id]
            if info["frames"] >= MIN_TRACK_FRAMES and not info["alerta_enviada"]:
                enviar_telegram(frame, (x1, y1, x2, y2), track_id, reincidencia)
                info["alerta_enviada"] = True
                info["ultima"] = datetime.datetime.now()

    cap.release()

def cargar_modelo():
    modelo_path = "runs/detect/train3/weights/best.pt"
    if os.path.exists(modelo_path):
        print(f"[INFO] Cargando modelo ya entrenado: {modelo_path}")
        return YOLO(modelo_path)
    else:
        print("[ERROR] No se encontró el modelo entrenado. Asegúrate de tener best.pt.")
        exit(1)

# ---------------- RUTAS -----------------
@app.route("/")
def index():
    return render_template("index.html")

# ---------------- MAIN -----------------
if __name__ == "__main__":
    modelo_yolo = cargar_modelo()
    socketio.start_background_task(procesar_camara, modelo_yolo)
    socketio.run(app, host="0.0.0.0", port=5000, debug=False)

