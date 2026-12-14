from flask import Flask, render_template, jsonify
import pickle
import numpy as np
import requests

app = Flask(__name__)

# --- Model aur Label Encoder Load Karna ---
with open('crop_model.pkl', 'rb') as model_file:
    model = pickle.load(model_file)

with open('label_encoder.pkl', 'rb') as encoder_file:
    le = pickle.load(encoder_file)

DATA_URL = "http://10.57.44.135/data"

# Dummy conversion functions (apne according adjust kar lena)
def convert_raw_to_ph(raw_ph):
    return float(raw_ph) / 10.0

def convert_raw_to_rainfall(raw_rain):
    max_adc = 4095
    rain_intensity = max_adc - float(raw_rain)
    return max(0.0, rain_intensity * 0.1)

# Base Route: Sirf page load karne ke liye
@app.route('/')
def home():
    return render_template('index.html')

# API Route: Yeh har 2 second me JavaScript se call hoga
@app.route('/get_prediction', methods=['GET'])
def get_prediction():
    try:
        response = requests.get(DATA_URL, timeout=1.5) # Timeout kam rakha hai taaki 2s me response aa jaye
        if response.status_code == 200:
            sensor_data = response.json()
            
            n = float(sensor_data.get('nitrogen', 0))
            p = float(sensor_data.get('phosphorus', 0))
            k = float(sensor_data.get('potassium', 0))
            temp = float(sensor_data.get('temperature', 0))
            humidity = float(sensor_data.get('humidity', 0))
            
            ph = convert_raw_to_ph(sensor_data.get('phRaw', 70))
            rainfall = convert_raw_to_rainfall(sensor_data.get('rainRaw', 4095))
            
            # Model prediction
            features = [n, p, k, temp, humidity, ph, rainfall]
            input_data = np.array([features])
            encoded_prediction = model.predict(input_data)
            predicted_crop = le.inverse_transform(encoded_prediction)[0]
            
            # JSON format me response bhejna
            return jsonify({
                "status": "success",
                "crop": predicted_crop.upper(),
                "sensors": {"N": n, "P": p, "K": k, "temp": temp, "humidity": humidity, "ph": ph, "rain": round(rainfall, 2)}
            })
        else:
            return jsonify({"status": "error", "message": "Hardware se data nahi mila"})
            
    except Exception as e:
        return jsonify({"status": "error", "message": str(e)})

if __name__ == '__main__':
    app.run(debug=True)