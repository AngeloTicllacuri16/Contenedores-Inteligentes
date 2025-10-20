from flask import Flask, jsonify, request
from flask_cors import CORS
import tensorflow as tf
from tensorflow.keras.preprocessing import image
import numpy as np
from PIL import Image
import io
import os
from datetime import datetime
from flask import Flask, jsonify, request, render_template 

app = Flask(__name__)
CORS(app)

# ==== Cargar modelo ====
MODEL_PATH = "modelo_reciclaje_resnet50.keras"
model = None 

print("Verificando existencia del modelo...")

if os.path.exists(MODEL_PATH):
    print(f"Archivo encontrado: {MODEL_PATH}")
    try:
        model = tf.keras.models.load_model(MODEL_PATH)
        print("Modelo cargado correctamente.")
    except Exception as e:
        print("Error al cargar el modelo:")
        print(e)
else:
    print(f"No se encontró el archivo {MODEL_PATH} en la carpeta actual.")
    print("Archivos en el directorio actual:")
    print(os.listdir())

CLASS_NAMES = ['carton', 'papel', 'plastico']

# ==== Crear carpeta para guardar imágenes ====
SAVE_DIR = "capturas"
os.makedirs(SAVE_DIR, exist_ok=True)

@app.route('/')
def home():
    return jsonify({"mensaje": "Servidor Flask IoT funcionando correctamente"})

@app.route('/predict', methods=['POST'])
def predict():
    global model
    if model is None:
        return jsonify({'error': 'El modelo no se cargó correctamente en el servidor'}), 500

    if 'file' not in request.files:
        return jsonify({'error': 'No se envió ninguna imagen'}), 400

    file = request.files['file']

    # ==== Guardar la imagen recibida ====
    try:
        # Generar nombre con fecha y hora
        timestamp = datetime.now().strftime("%Y%m%d_%H%M%S")
        filename = f"{SAVE_DIR}/captura_{timestamp}.jpg"

        # Guardar en disco
        file.seek(0)  # reiniciar puntero
        with open(filename, 'wb') as f:
            f.write(file.read())

        print(f"Imagen guardada en: {filename}")

        # Volver a leer para predicción
        img = Image.open(filename).convert('RGB')
    except Exception as e:
        return jsonify({'error': f'Error al guardar la imagen: {str(e)}'}), 500

    # ==== Procesamiento ====
    img = img.resize((224, 224))
    img_array = image.img_to_array(img)
    img_array = np.expand_dims(img_array, axis=0)
    img_array = tf.keras.applications.resnet50.preprocess_input(img_array)

    preds = model.predict(img_array)
    pred_class = CLASS_NAMES[np.argmax(preds[0])]
    confidence = float(np.max(preds[0]))

    return jsonify({
        'prediccion': pred_class,
        'confianza': round(confidence * 100, 2),
        'archivo': filename
    })

# ==== VARIABLES GLOBALES PARA NIVELES ====
niveles = {"papel": 0, "carton": 0, "plastico": 0}

# ==== ENDPOINT PARA RECIBIR NIVELES DEL ESP32 ====
@app.route('/material', methods=['POST'])
def recibir_niveles():
    global niveles
    try:
        data = request.get_json()
        if data:
            niveles = data
            print("📊 Niveles actualizados:", niveles)
            return jsonify({"status": "ok"}), 200
        else:
            return jsonify({"error": "No se recibieron datos"}), 400
    except Exception as e:
        print("❌ Error al recibir niveles:", e)
        return jsonify({"error": str(e)}), 500

# ==== ENDPOINT PARA ENVIAR LOS NIVELES AL DASHBOARD ====
@app.route('/niveles', methods=['GET', 'POST'])
def obtener_niveles():
    global niveles
    if request.method == 'POST':
        data = request.get_json()
        if data:
            niveles.update(data)
            print(f"📡 Niveles actualizados desde POST: {niveles}")
            return jsonify({"mensaje": "Niveles actualizados correctamente"}), 200
        return jsonify({"error": "No se recibieron datos"}), 400
    else:  # GET
        return jsonify(niveles)

# ==== DASHBOARD HTML ====
@app.route('/dashboard')
def dashboard():
    return render_template('dashboard.html')

if __name__ == '__main__':
    app.run(host='0.0.0.0', port=5000, debug=True)