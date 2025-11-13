from flask import Flask, request, jsonify
import joblib
import pandas as pd

app = Flask(__name__)

# 🔹 Cargar el modelo entrenado
model = joblib.load('modelo_dengue.pkl')

# 🔹 Ruta de predicción
@app.route('/predict', methods=['POST'])
def predict():
    try:
        data = request.get_json()
        temp = data['Temperatura']
        hum = data['Humedad']
        lluv = data['Lluvia']

        # Crear DataFrame para el modelo
        X = pd.DataFrame([[temp, hum, lluv]], columns=['Temperatura', 'Humedad', 'Lluvia'])
        pred = model.predict(X)[0]

        return jsonify({
            'Temperatura': temp,
            'Humedad': hum,
            'Lluvia': lluv,
            'Casos_Predichos_Dengue': round(float(pred), 2)
        })

    except Exception as e:
        return jsonify({'error': str(e)}), 400

# 🔹 Ejecutar el servidor
if __name__ == '__main__':
    app.run(host='0.0.0.0', port=8000)
