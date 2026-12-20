from flask import Flask, render_template, request, redirect, url_for
import pickle
import numpy as np
import os
import webbrowser
from threading import Timer

app = Flask(__name__)

# Model check aur load karein
if not os.path.exists('cancer_model.pkl'):
    import model
model_ml = pickle.load(open('cancer_model.pkl', 'rb'))

@app.route('/')
def home():
    return render_template('index.html')

@app.route('/detection')
def detection():
    return render_template('detection.html')

@app.route('/about')
def about():
    return render_template('about.html')

@app.route('/disclaimer')
def disclaimer():
    return render_template('disclaimer.html')

@app.route('/predict', methods=['POST'])
def predict():
    try:
        int_features = [float(x) for x in request.form.values()]
        final_features = [np.array(int_features)]
        prediction = model_ml.predict(final_features)
        output = "High Risk of Lung Cancer" if prediction[0] == 1 else "Low Risk / Normal"
        return render_template('result.html', prediction_text=f'Diagnosis Result: {output}')
    except Exception as e:
        return render_template('result.html', prediction_text=f'Error: {str(e)}')

if __name__ == '__main__':
    Timer(1, lambda: webbrowser.open("http://127.0.0.1:5000/")).start()
    app.run(debug=True)