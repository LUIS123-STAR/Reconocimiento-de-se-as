import sys
import os
import numpy as np
import pandas as pd
import joblib
import threading
import time

from sklearn.ensemble import RandomForestClassifier
from sklearn.model_selection import train_test_split
from sklearn.preprocessing import LabelEncoder, StandardScaler
from gtts import gTTS
from kivy.core.audio import SoundLoader 

from kivy.app import App
from kivy.uix.boxlayout import BoxLayout
from kivy.uix.button import Button
from kivy.uix.label import Label
from kivy.clock import Clock
from kivy.uix.popup import Popup
from kivy.uix.textinput import TextInput
from kivy.logger import Logger
from kivy.graphics.texture import Texture
from kivy.uix.image import Image
import mediapipe as mp
import cv2
csv_file = "sign_data.csv"
audio_file = "current_prediction.mp3"
model_files = ["sign_model.pkl", "scaler.pkl", "label_encoder.pkl"]

mp_hands = mp.solutions.hands
mp_draw = mp.solutions.drawing_utils

hand_landmark_drawing_spec = mp_draw.DrawingSpec(color=(0, 255, 0), thickness=2, circle_radius=2)
hand_connection_drawing_spec = mp_draw.DrawingSpec(color=(255, 0, 0), thickness=2)

model, scaler, encoder = None, None, None
label = ""
last_prediction = ""
say_count = 0
say_delay = 30
prediction_interval = 3
data = []
columns = None
processed_frame_bgr = None
frame_lock = threading.Lock()
# Bandera para rastrear si MediaPipe está detectando manos
hand_detected = False

class CameraHandler(threading.Thread):
    def __init__(self, hands_model):
        super().__init__()
        self.daemon = True
        self.stop_event = threading.Event()
        self.hands = hands_model
        self.cap = cv2.VideoCapture(0)  
        if not self.cap.isOpened():
             self.cap = cv2.VideoCapture(1)
        self.cap.set(cv2.CAP_PROP_FRAME_WIDTH, 640)
        self.cap.set(cv2.CAP_PROP_FRAME_HEIGHT, 480)
        Logger.info("CameraHandler: Inicializado el objeto de captura de OpenCV.")

    def run(self):
        global processed_frame_bgr, frame_lock, hand_detected

        if not self.cap.isOpened():
            Logger.error("CameraHandler: No se pudo abrir la cámara.")
            return

        while not self.stop_event.is_set():
            ret, frame = self.cap.read()
            if not ret:
                Logger.warning("CameraHandler: No se pudo leer el frame.")
                time.sleep(0.1)
                continue
            results = self.hands.process(frame)
            hand_detected = bool(results.multi_hand_landmarks) 

            if results.multi_hand_landmarks:
                for hand_landmarks in results.multi_hand_landmarks:
                    mp_draw.draw_landmarks(
                        image=frame,
                        landmark_list=hand_landmarks,
                        connections=mp_hands.HAND_CONNECTIONS,
                        landmark_drawing_spec=hand_landmark_drawing_spec,
                        connection_drawing_spec=hand_connection_drawing_spec
                    )

            app_instance = App.get_running_app()
            if hasattr(app_instance, 'mode'):
                if app_instance.mode == 1:
                    app_instance.capturar_muestra(results)
                elif app_instance.mode == 3:
                    app_instance.reconocer_seña(results)

            with frame_lock:
                processed_frame_bgr = frame.copy()

            time.sleep(1.0 / 30.0)

        self.cap.release()
        Logger.info("CameraHandler: Hilo de cámara detenido y liberado.")

    def stop(self):
        self.stop_event.set()

class AplicacionIA(App):

    def build(self):
        global columns
        self.hands = mp_hands.Hands(
            static_image_mode=False,
            max_num_hands=2,
            min_detection_confidence=0.7,
            min_tracking_confidence=0.7
        )
        self.mode = 0
        self.initialize_columns()
        self.frame_count = 0
        self.audio_lock = threading.Lock()
        self.current_sound = None

        self.camera_handler = CameraHandler(self.hands)
        self.camera_handler.start()

        layout_principal = BoxLayout(orientation='vertical')
        self.image_display = Image(size_hint_y=0.7)
        layout_principal.add_widget(self.image_display)

        self.etiqueta_estado = Label(
            text="Presiona un botón para comenzar.",
            size_hint_y=0.1,
            color=(0.8, 0.8, 0.8, 1)
        )
        layout_principal.add_widget(self.etiqueta_estado)

        self.cargar_modelo()

        button_layout = BoxLayout(size_hint_y=0.15)
        self.btn_captura = Button(text="1. Captura", on_press=self.menu_captura)
        self.btn_entrenar = Button(text="2. Entrenar", on_press=self.menu_entrenar)
        self.btn_reconocer = Button(text="3. Reconocer", on_press=self.menu_reconocer)

        button_layout.add_widget(self.btn_captura)
        button_layout.add_widget(self.btn_entrenar)
        button_layout.add_widget(self.btn_reconocer)

        layout_principal.add_widget(button_layout)

        Clock.schedule_interval(self.update, 1.0 / 30.0)

        return layout_principal

    def on_stop(self):
        self.camera_handler.stop()

    def update(self, dt):
        global processed_frame_bgr, frame_lock, say_count, last_prediction, hand_detected

        self.frame_count += 1

        with frame_lock:
            frame = processed_frame_bgr

        if frame is not None:
            frame = cv2.flip(frame, 0)
            buf = frame.tobytes()

            image_texture = Texture.create(size=(frame.shape[1], frame.shape[0]), colorfmt='bgr')
            image_texture.blit_buffer(buf, colorfmt='bgr', bufferfmt='ubyte')
            self.image_display.texture = image_texture
        if self.mode == 3:
            if say_count > 0:
                self.etiqueta_estado.text = f"RECONOCIENDO: {last_prediction}"
                self.etiqueta_estado.color = (0, 0.7, 1, 1)
                say_count -= 1
            elif hand_detected:
                self.etiqueta_estado.text = "RECONOCIENDO: (Analizando...)"
                self.etiqueta_estado.color = (0.8, 0.8, 0.8, 1)
            else:
                self.etiqueta_estado.text = "RECONOCIENDO: (Mano no detectada por MediaPipe)"
                self.etiqueta_estado.color = (1, 0.5, 0, 1)
    def speak_prediction(self, text):
        if self.audio_lock.acquire(blocking=False):
            threading.Thread(target=self._generate_and_play, args=(text,)).start()

    def _generate_and_play(self, text):
        try:
            tts = gTTS(text, lang='es')
            tts.save(audio_file)
            Logger.info(f"TTS: Audio generado para '{text}'.")

            self.current_sound = SoundLoader.load(audio_file)
            if self.current_sound:
                self.current_sound.play()
                time.sleep(2) 
            
            # 3. Limpiar archivo
            if os.path.exists(audio_file):
                os.remove(audio_file)

        except Exception as e:
            Logger.error(f"TTS Error: No se pudo generar o reproducir el audio: {e}")
        finally:
            self.audio_lock.release()
            self.current_sound = None

    def initialize_columns(self):
        global columns
        columns = [f"hand_{hand}lm{i}_{coord}"
                   for hand in [0, 1]
                   for i in range(21)
                   for coord in ['x', 'y', 'z']] + ['label']

    def guardar_datos_capturados(self):
        global data, columns, csv_file
        if not data: return

        df_new = pd.DataFrame(data, columns=columns)
        
        if os.path.exists(csv_file) and os.path.getsize(csv_file) > 0:
            try:
                df_old = pd.read_csv(csv_file)
                df = pd.concat([df_old, df_new], ignore_index=True)
            except Exception as e:
                Logger.error(f"Error al leer/concatenar CSV: {e}. Sobrescribiendo...")
                df = df_new
        else:
            df = df_new

        df.to_csv(csv_file, index=False)
        data = [] 
        Logger.info(f"Datos: {len(df_new)} muestras guardadas a {csv_file}. Total: {len(df)}.")

    def cargar_modelo(self):
        global model, scaler, encoder
        try:
            if all(os.path.exists(f) for f in model_files):
                model = joblib.load("sign_model.pkl")
                scaler = joblib.load("scaler.pkl")
                encoder = joblib.load("label_encoder.pkl")
                self.etiqueta_estado.text = "Modelo de IA cargado. ¡Listo!"
                self.etiqueta_estado.color = (0, 1, 0, 1) 
            else:
                self.etiqueta_estado.text = "Modelo no encontrado. Captura y entrena."
                self.etiqueta_estado.color = (1, 0, 0, 1) 
        except Exception as e:
            self.etiqueta_estado.text = f"Error al cargar modelo: {e}"
            self.etiqueta_estado.color = (1, 0.5, 0, 1) 

    def capturar_muestra(self, results):
        global label, data, say_count
        if self.frame_count % prediction_interval == 0:
            if results.multi_hand_landmarks:
                row = []
                hand_landmarks = results.multi_hand_landmarks[0]
                for lm in hand_landmarks.landmark:
                    row.extend([lm.x, lm.y, lm.z])
                
                while len(row) < 2 * 21 * 3: 
                    row.append(0.0)

                row.append(label)
                data.append(row)
                Logger.info(f"Captura: Muestra de '{label}' capturada.")
                Clock.schedule_once(lambda dt: setattr(self.etiqueta_estado, 'text', f"CAPTURA: {label} ({len(data)} muestras)"), 0)
                say_count = say_delay 

    def entrenar_modelo(self):
        global model, scaler, encoder, columns, csv_file

        try:
            df = pd.read_csv(csv_file)
            
            if df.empty:
                self.mostrar_mensaje_popup("El archivo CSV está vacío después de guardar.", "Advertencia")
                return
                
            X = df.drop('label', axis=1)
            y = df['label']

            scaler = StandardScaler()
            X_scaled = scaler.fit_transform(X)

            encoder = LabelEncoder()
            y_encoded = encoder.fit_transform(y)

            if len(np.unique(y_encoded)) < 2:
                self.mostrar_mensaje_popup("Se necesitan al menos 2 clases (señas) diferentes para entrenar el modelo.", "Advertencia")
                return

            X_train, X_test, y_train, y_test = train_test_split(X_scaled, y_encoded, test_size=0.2, random_state=42)

            model = RandomForestClassifier(n_estimators=100, random_state=42)
            model.fit(X_train, y_train)

            joblib.dump(model, "sign_model.pkl")
            joblib.dump(scaler, "scaler.pkl")
            joblib.dump(encoder, "label_encoder.pkl")

            self.etiqueta_estado.text = f"Modelo entrenado y guardado. Precisión: {model.score(X_test, y_test):.2f}"
            self.etiqueta_estado.color = (0, 1, 0, 1)
            self.mostrar_mensaje_popup("El modelo ha sido entrenado y guardado con éxito.", "Entrenamiento Completo")

        except Exception as e:
            self.etiqueta_estado.text = f"Error durante el entrenamiento: {e}"
            self.etiqueta_estado.color = (1, 0, 0, 1)
            self.mostrar_mensaje_popup(f"Error durante el entrenamiento: {e}", "Error de Entrenamiento")

    def reconocer_seña(self, results):
        global model, scaler, encoder, last_prediction, say_count
        if self.frame_count % prediction_interval == 0 and model and scaler and encoder:
            if results.multi_hand_landmarks:
                row = []
                hand_landmarks = results.multi_hand_landmarks[0]
                for lm in hand_landmarks.landmark:
                    row.extend([lm.x, lm.y, lm.z])

                while len(row) < 2 * 21 * 3:
                    row.append(0.0)

                hand_data = np.array(row).reshape(1, -1)

                if scaler and hand_data.shape[1] == scaler.n_features_in_:
                    hand_data_scaled = scaler.transform(hand_data)
                    prediction_encoded = model.predict(hand_data_scaled)
                    current_prediction = encoder.inverse_transform(prediction_encoded)[0]

                    if current_prediction != last_prediction:
                        last_prediction = current_prediction
                        say_count = say_delay
                        self.speak_prediction(current_prediction) 
                else:
                    last_prediction = ""
            else:
                last_prediction = ""
        elif not (model and scaler and encoder):
            Clock.schedule_once(lambda dt: setattr(self.etiqueta_estado, 'text', "RECONOCIENDO: Modelo no cargado."), 0)


    def mostrar_mensaje_popup(self, mensaje, titulo="Info"):
        popup_layout = BoxLayout(orientation='vertical', padding=10)
        popup_layout.add_widget(Label(text=mensaje))
        close_button = Button(text="Cerrar", size_hint_y=0.2, on_press=lambda x: popup.dismiss())
        popup_layout.add_widget(close_button)
        popup = Popup(title=titulo, content=popup_layout, size_hint=(0.8, 0.4))
        popup.open()

    def menu_captura(self, instance):
        popup_layout = BoxLayout(orientation='vertical', padding=10, spacing=10)
        popup_layout.add_widget(Label(text="Palabra para la seña:"))
        self.input_label = TextInput(multiline=False)
        popup_layout.add_widget(self.input_label)

        def set_label_and_start(btn):
            global label
            if self.input_label.text.strip():
                label = self.input_label.text.strip()
                self.mode = 1
                self.etiqueta_estado.text = f"Modo CAPTURA: {label}"
                popup.dismiss()
            else:
                self.mostrar_mensaje_popup("La etiqueta no puede estar vacía.", "Advertencia")

        start_button = Button(text="Iniciar Captura", size_hint_y=0.3, on_press=set_label_and_start)
        popup_layout.add_widget(start_button)
        popup = Popup(title="Entrada de Seña", content=popup_layout, size_hint=(0.8, 0.5))
        popup.open()

    def menu_entrenar(self, instance):
        self.guardar_datos_capturados() 
        if os.path.exists(csv_file) and os.path.getsize(csv_file) > 0:
            self.mode = 2
            self.etiqueta_estado.text = "Iniciando Entrenamiento..."
            self.entrenar_modelo() 
        else:
            self.mostrar_mensaje_popup("No hay datos CSV para entrenar. Captura muestras primero.", "Error")

    def menu_reconocer(self, instance):
        global model, scaler, encoder
        if model and scaler and encoder:
            self.mode = 3
            self.etiqueta_estado.text = "Modo RECONOCIMIENTO activo."
        else:
            self.mostrar_mensaje_popup("Entrena el modelo primero.", "Error")
if __name__ == '__main__':
    AplicacionIA().run()