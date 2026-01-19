from flask import Flask, render_template, request
import joblib
import numpy as np
import os

app = Flask(__name__)

# 1. Load the saved Pipeline (Scaler + Model)
# This ensures feature handling is consistent between training and inference
model_path = os.path.join(os.path.dirname(__file__), 'model', 'breast_cancer_model.pkl')
try:
    model = joblib.load(model_path)
except Exception as e:
    print(f"Error loading model: {e}")

@app.route('/')
def home():
    return render_template('index.html')

@app.route('/predict', methods=['POST'])
def predict():
    if request.method == 'POST':
        try:
            # 2. Extract inputs from the form
            features = [
                float(request.form['radius_mean']),
                float(request.form['texture_mean']),
                float(request.form['perimeter_mean']),
                float(request.form['area_mean']),
                float(request.form['smoothness_mean'])
            ]
            
            # 3. Predict using the Pipeline
            # Note: The pipeline handles the scaling automatically!
            final_features = np.array([features])
            prediction = model.predict(final_features)
            
            # 4. Map numeric result to human-readable text
            result = "Malignant" if prediction[0] == 1 else "Benign"
            
            return render_template('index.html', 
                                 prediction_text=f'The tumor is predicted to be: {result}')
        
        except ValueError:
            # Clearer user-facing error message for bad inputs
            return render_template('index.html', 
                                 prediction_text='Error: Invalid input. Please enter numeric values only.')
        except Exception as e:
            return render_template('index.html', 
                                 prediction_text='An unexpected error occurred during prediction.')

if __name__ == "__main__":
    # Removed debug=True for production safety
    app.run()