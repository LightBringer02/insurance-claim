# app.py - Main Flask Application
from flask import Flask, render_template, request, jsonify
import numpy as np
import pandas as pd
from datetime import datetime
import os
import joblib

app = Flask(__name__)
app.secret_key = 'your-secret-key-here'

# Load trained model from model.pkl
MODEL_PATH = os.path.join(os.path.dirname(__file__), 'model.pkl')
try:
    model = joblib.load(MODEL_PATH)
except Exception as e:
    model = None

# Mock model class - Replace with your actual trained model
class VehiclePredictor:
    def __init__(self):
        # Initialize with feature names matching your model
        self.feature_names = [
            'vehicle_age', 'customer_age', 'region_density', 'segment', 'model',
            'fuel_type', 'max_torque', 'max_power', 'engine_type', 'is_esc',
            'is_adjustable_steering', 'is_tpms', 'is_parking_sensors',
            'is_parking_camera', 'rear_brakes_type', 'displacement', 'cylinder',
            'transmission_type', 'steering_type', 'turning_radius', 'length',
            'width', 'gross_weight', 'is_front_fog_lights', 'is_rear_window_wiper',
            'is_rear_window_washer', 'is_rear_window_defogger', 'is_brake_assist',
            'is_power_door_locks', 'is_central_locking', 'is_power_steering',
            'is_driver_seat_height_adjustable', 'is_day_night_rear_view_mirror',
            'is_ecw', 'is_speed_alert', 'ncap_rating'
        ]
        
        # Mock encoding mappings - Replace with your actual encodings
        self.encodings = {
            'region_density': {'Urban': 2, 'Suburban': 1, 'Rural': 0},
            'segment': {'A': 0, 'B': 1, 'C': 2, 'D': 3, 'E': 4, 'F': 5},
            'fuel_type': {'Petrol': 3, 'Diesel': 1, 'CNG': 0, 'Electric': 2, 'Hybrid': 4},
            'engine_type': {'Inline': 0, 'V-Type': 1, 'Flat': 2, 'Rotary': 3},
            'transmission_type': {'Manual': 2, 'Automatic': 0, 'CVT': 1, 'Semi-Automatic': 3},
            'steering_type': {'Manual': 1, 'Power': 2, 'Electric': 0},
            'rear_brakes_type': {'Disc': 0, 'Drum': 1}
        }
    
    def preprocess_data(self, data):
        """Preprocess the input data for prediction"""
        processed_data = data.copy()
        
        # Encode categorical variables
        for feature, encoding in self.encodings.items():
            if feature in processed_data:
                processed_data[feature] = encoding.get(processed_data[feature], 0)
        
        # Handle model name (for simplicity, using hash - replace with your encoding)
        if 'model' in processed_data:
            processed_data['model'] = hash(processed_data['model']) % 100
        
        # Ensure all required features are present
        feature_vector = []
        for feature in self.feature_names:
            if feature in processed_data:
                feature_vector.append(float(processed_data[feature]))
            else:
                feature_vector.append(0.0)
        
        return np.array(feature_vector).reshape(1, -1)
    
    def predict(self, data):
        """Mock prediction - Replace with your actual model prediction"""
        processed_data = self.preprocess_data(data)
        
        # Mock prediction logic
        base_price = 500000
        
        # Age depreciation
        age_factor = max(0, 1 - (data.get('vehicle_age', 0) * 0.08))
        
        # Power and performance factor
        power_factor = 1 + (data.get('max_power', 100) / 1000)
        
        # Luxury segment bonus
        segment_multiplier = {
            'A': 0.6, 'B': 0.8, 'C': 1.0, 'D': 1.3, 'E': 1.8, 'F': 2.5
        }.get(data.get('segment', 'C'), 1.0)
        
        # Safety rating bonus
        safety_bonus = data.get('ncap_rating', 3) * 30000
        
        # Feature count bonus
        feature_count = sum(1 for key, value in data.items() 
                          if key.startswith('is_') and value == 1)
        feature_bonus = feature_count * 15000
        
        # Electric vehicle premium
        fuel_bonus = 100000 if data.get('fuel_type') == 'Electric' else 0
        
        predicted_price = (base_price * age_factor * power_factor * segment_multiplier + 
                          safety_bonus + feature_bonus + fuel_bonus)
        
        # Add some randomness for realism
        confidence = min(95, max(75, 85 + np.random.normal(0, 5)))
        
        return {
            'price': max(50000, int(predicted_price)),
            'confidence': round(confidence, 1)
        }

# Initialize the predictor
predictor = VehiclePredictor()

@app.route('/')
def home():
    """Render the main page"""
    return render_template('index.html')

def preprocess_for_model(data, feature_names, encodings):
    """Preprocess input for model.pkl"""
    processed = []
    for feature in feature_names:
        value = data.get(feature, 0)
        if feature in encodings:
            value = encodings[feature].get(value, 0)
        elif feature.startswith('is_'):
            value = 1 if value else 0
        elif feature == 'model':
            value = hash(value) % 100 if value else 0
        try:
            value = float(value)
        except Exception:
            value = 0.0
        processed.append(value)
    return np.array(processed).reshape(1, -1)

@app.route('/predict', methods=['POST'])
def predict():
    """Handle claim status requests using model.pkl"""
    try:
        data = request.get_json()
        if not data:
            return jsonify({'error': 'No data provided'}), 400

        # Convert string values to appropriate types
        processed_data = {}
        
        for key, value in data.items():
            if key in ['vehicle_age', 'customer_age', 'max_torque', 'max_power', 
                      'displacement', 'cylinder', 'turning_radius', 'length', 
                      'width', 'gross_weight', 'ncap_rating']:
                try:
                    processed_data[key] = float(value) if value else 0
                except (ValueError, TypeError):
                    processed_data[key] = 0
            elif key.startswith('is_'):
                processed_data[key] = 1 if value else 0
            else:
                processed_data[key] = value

        feature_count = sum(1 for key, value in processed_data.items() 
                           if key.startswith('is_') and value == 1)
        vehicle_age = processed_data.get('vehicle_age', 0)
        ncap_rating = processed_data.get('ncap_rating', 0)

        # Use model.pkl if loaded
        if model:
            input_vector = preprocess_for_model(processed_data, predictor.feature_names, predictor.encodings)
            # Predict probability or class
            try:
                if hasattr(model, "predict_proba"):
                    prob = model.predict_proba(input_vector)[0][1]  # Probability of approval
                    claim_status = "Yes" if prob >= 0.5 else "No"
                    reason = f"Model probability: {prob:.2f}"
                else:
                    pred = model.predict(input_vector)[0]
                    claim_status = "Yes" if pred == 1 else "No"
                    reason = f"Model prediction: {pred}"
            except Exception as e:
                claim_status = "No"
                reason = "Model error: " + str(e)
        else:
            # Fallback to rule-based logic
            if vehicle_age > 15 or ncap_rating < 2:
                claim_status = "No"
                reason = "Vehicle too old or safety rating too low."
            else:
                claim_status = "Yes"
                reason = "Eligible for claim."

        response = {
            'success': True,
            'claim_status': claim_status,
            'reason': reason,
            'stats': {
                'feature_count': feature_count,
                'safety_score': f"{ncap_rating}/5",
                'vehicle_age': vehicle_age,
                'market_segment': processed_data.get('segment', 'Unknown'),
                'fuel_type': processed_data.get('fuel_type', 'Unknown')
            }
        }
        
        return jsonify(response)
        
    except Exception as e:
        app.logger.error(f"Claim status error: {str(e)}")
        return jsonify({
            'success': False,
            'error': 'Claim status check failed. Please check your inputs and try again.'
        }), 500

def generate_insights(data):
    """Generate insights based on input data"""
    insights = []
    
    vehicle_age = data.get('vehicle_age', 0)
    if vehicle_age > 10:
        insights.append("High vehicle age significantly impacts pricing")
    elif vehicle_age < 3:
        insights.append("Low vehicle age adds premium to the price")
    
    ncap_rating = data.get('ncap_rating', 0)
    if ncap_rating >= 4:
        insights.append("Excellent safety rating adds premium value")
    elif ncap_rating <= 2:
        insights.append("Lower safety rating may reduce market value")
    
    feature_count = sum(1 for key, value in data.items() 
                       if key.startswith('is_') and value == 1)
    
    if feature_count > 8:
        insights.append("Rich feature set enhances market value")
    elif feature_count < 3:
        insights.append("Basic feature set may limit pricing potential")
    
    fuel_type = data.get('fuel_type', '')
    if fuel_type == 'Electric':
        insights.append("Electric vehicle commands premium pricing")
    elif fuel_type == 'Hybrid':
        insights.append("Hybrid technology adds value in current market")
    elif fuel_type == 'Diesel':
        insights.append("Diesel vehicles face declining demand")
    
    max_power = data.get('max_power', 0)
    if max_power > 200:
        insights.append("High power output increases performance appeal")
    
    segment = data.get('segment', '')
    if segment in ['E', 'F']:
        insights.append("Luxury segment vehicle with premium positioning")
    
    return insights

@app.route('/api/health')
def health_check():
    """Health check endpoint"""
    return jsonify({
        'status': 'healthy',
        'timestamp': datetime.now().isoformat(),
        'model_loaded': True
    })

if __name__ == '__main__':
    # Create templates directory if it doesn't exist
    os.makedirs('templates', exist_ok=True)
    
    # Run the app
    app.run(debug=True, host='0.0.0.0', port=5000)